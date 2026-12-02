"""Reads the Lakehouse tables straight from OneLake (service principal) and builds the search index."""
import os

import numpy as np
import pandas as pd

import kp

EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
EMBED_VERSION = os.environ.get("EMBED_VERSION", "v1")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-5-mini")


def _storage_options() -> dict:
    return {"azure_tenant_id": os.environ["AZ_TENANT_ID"],
            "azure_client_id": os.environ["AZ_CLIENT_ID"],
            "azure_client_secret": os.environ["AZ_CLIENT_SECRET"],
            "use_fabric_endpoint": "true"}


def table_uri(name: str) -> str:
    """'silver.chunks' -> abfss URI of the Delta table in the schema-enabled Lakehouse."""
    workspace = os.environ.get("ONELAKE_WORKSPACE", "fabric_knowledge_test")
    lakehouse = os.environ.get("ONELAKE_LAKEHOUSE", "lh_knowledge")
    schema, table = name.split(".")
    return f"abfss://{workspace}@onelake.dfs.fabric.microsoft.com/{lakehouse}.Lakehouse/Tables/{schema}/{table}"


def read_table(name: str) -> pd.DataFrame:
    # datafusion engine: the default engine cannot read tables that use deletion vectors
    from deltalake import DeltaTable
    return DeltaTable(table_uri(name), storage_options=_storage_options()).to_pandas(engine="datafusion")


def build_index_frames(chunks: pd.DataFrame, embeddings: pd.DataFrame, embed_model: str, embed_version: str):
    """Join chunks to their embeddings (keyed on chunk_sha256, as in the notebooks)."""
    emb = (embeddings[(embeddings.embed_model == embed_model) & (embeddings.embed_version == embed_version)]
           .drop_duplicates("chunk_sha256")[["chunk_sha256", "embedding"]])
    cols = ["chunk_id", "source_path", "chunk_index", "text", "chunk_sha256", "access_level"]
    merged = chunks[cols].merge(emb, on="chunk_sha256", how="inner").reset_index(drop=True)
    vectors = np.array(merged.pop("embedding").tolist(), dtype=np.float32)
    return merged, vectors


def make_client():
    from openai import AzureOpenAI
    return AzureOpenAI(azure_endpoint=os.environ["AOAI_ENDPOINT"], api_key=os.environ["AOAI_KEY"],
                       api_version=os.environ.get("AOAI_API_VERSION", "2024-10-21"))


def load_index() -> kp.Index:
    chunks_df, vectors = build_index_frames(read_table("silver.chunks"), read_table("silver.chunk_embeddings"),
                                            EMBED_MODEL, EMBED_VERSION)
    return kp.Index(chunks_df, vectors, make_client(), embed_model=EMBED_MODEL, chat_model=CHAT_MODEL,
                    top_k=5, routing=True)
