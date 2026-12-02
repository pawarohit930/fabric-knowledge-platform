"""Run with: python tests/test_app.py   (no Streamlit, Azure or network needed)."""
import contextlib
import os
import runpy
import sys
import tempfile
import types
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ["STATE_PATH"] = os.path.join(tempfile.mkdtemp(), "usage.json")
os.environ["APP_PASSWORD"] = "letmein"
os.environ["DAILY_LIMIT"] = "3"
os.environ["SESSION_LIMIT"] = "2"

import admin_views, data, kp, limits   # noqa: E402

# ------------------------------------------------------------------ fake data
rng = np.random.default_rng(1)
paths = ["policies/travel.md", "policies/leave.md", "runbooks/auth-service-runbook.md",
         "tickets/incidents/INC-2057.json", "meetings/2026-07-07-beacon.md"]
chunks = pd.DataFrame({"chunk_id": [f"c{i}" for i in range(5)], "source_path": paths, "chunk_index": 0,
                       "text": [f"text about {p}" for p in paths], "chunk_sha256": [f"h{i}" for i in range(5)],
                       "access_level": [kp.level_for(p) for p in paths]})
emb = pd.DataFrame({"chunk_sha256": [f"h{i}" for i in range(5)] + ["h0"],
                    "embedding": [rng.normal(size=8).astype(np.float32) for _ in range(6)],
                    "embed_model": ["m"] * 5 + ["other"], "embed_version": ["v1"] * 6})

frames, vecs = data.build_index_frames(chunks, emb, "m", "v1")
assert len(frames) == 5 and vecs.shape == (5, 8) and "embedding" not in frames.columns
frames2, _ = data.build_index_frames(chunks, pd.concat([emb, emb.iloc[:1]]), "m", "v1")
assert len(frames2) == 5, "duplicate embeddings must not duplicate chunks"
assert data.table_uri("silver.chunks").endswith("lh_knowledge.Lakehouse/Tables/silver/chunks")

CHAT_TEXT = {"v": "Answer [1]."}
class FakeClient:
    def __init__(s):
        s.embeddings = NS(create=lambda model, input: NS(data=[NS(embedding=rng.normal(size=8).tolist())]))
        s.chat = NS(completions=NS(create=lambda model, messages: NS(choices=[NS(message=NS(content=CHAT_TEXT["v"]))])))

def fake_index():
    return kp.Index(frames, vecs, FakeClient(), embed_model="m", chat_model="c")

# ------------------------------------------------------------------ limits
assert limits.check_password("letmein", "letmein") and not limits.check_password("x", "letmein")
assert not limits.check_password("", "")
assert [limits.consume(3) for _ in range(4)] == [True, True, True, False]
assert limits.used_today() == 3
os.remove(os.environ["STATE_PATH"])

# ------------------------------------------------------------------ admin views
runs = pd.DataFrame({"run_id": ["a", "b"], "pipeline": "p", "status": ["Succeeded", "Failed"],
                     "failed_step": ["", "ingest"], "error_message": ["", "boom"],
                     "logged_at": pd.to_datetime(["2026-11-26", "2026-11-27"])})
assert admin_views.recent_runs(runs).iloc[0].status == "Failed"
dq = pd.DataFrame({"run_id": ["old", "new", "new"], "check_name": ["x", "a", "b"], "layer": "silver",
                   "failed_rows": [0, 0, 2], "total_rows": 10, "severity": ["warn", "error", "warn"],
                   "passed": [True, True, False],
                   "checked_at": pd.to_datetime(["2026-11-01", "2026-11-02", "2026-11-02"])})
d = admin_views.latest_dq(dq)
assert list(d.check_name) == ["b", "a"] and not d.iloc[0].passed
ans = pd.DataFrame({"question_set": ["easy"] * 4, "config": "c", "correct": [True, True, False, None],
                    "cites_expected_source": [True] * 4, "flags": ["", None, "no_citation", ""]})
s = admin_views.answer_summary(ans).iloc[0]
assert s.n == 4 and s.accuracy == 0.5 and s.flag_rate == 0.25
acc = pd.DataFrame({"principal": ["employee"] * 3, "clearance": 1, "leaked": [False] * 3,
                    "refused": [True, False, True], "expected_source_level": [2, 1, 2]})
a = admin_views.access_summary(acc).iloc[0]
assert (a.questions, a.leaks, a.refusals, a.needed_higher_clearance) == (3, 0, 2, 2)
lc = admin_views.level_counts(frames)
assert lc.chunks.sum() == 5

# ------------------------------------------------------------------ stub streamlit
class StopApp(Exception): pass
class Rerun(Exception): pass

def run_app(authed=True, page="Ask", role="employee", question="", press=("Ask",), session=None):
    out = []
    state = dict(session or {})
    if authed:
        state["authed"] = True
    if question:
        state["q"] = question
    class Deco:
        def __call__(self, *a, **k):
            return (lambda f: f) if not (a and callable(a[0])) else a[0]
        def clear(self): out.append(("cache_clear",))
    @contextlib.contextmanager
    def spinner(*a, **k): yield
    def rec(name):
        return lambda *a, **k: out.append((name, a, k))
    def button(label, **k):
        return label in press
    def text_input(label, **k):
        return state.get(k.get("key"), "") if k.get("key") else ("letmein" if label == "Access code" else "")
    def stop(): raise StopApp()
    def rerun(): raise Rerun()
    sidebar = NS(selectbox=lambda *a, **k: role, radio=lambda *a, **k: page, caption=rec("sb_caption"), info=rec("sb_info"))
    st = types.ModuleType("streamlit")
    st.__dict__.update(session_state=state, set_page_config=rec("cfg"), cache_resource=Deco(), cache_data=Deco(),
                       title=rec("title"), caption=rec("caption"), text_input=text_input, button=button,
                       write=rec("write"), markdown=rec("markdown"), info=rec("info"), warning=rec("warning"),
                       error=rec("error"), dataframe=rec("dataframe"), subheader=rec("subheader"),
                       metric=rec("metric"), spinner=spinner, stop=stop, rerun=rerun, sidebar=sidebar)
    sys.modules["streamlit"] = st
    try:
        runpy.run_path(os.path.join(HERE, "app.py"))
    except (StopApp, Rerun) as e:
        out.append((type(e).__name__,))
    return out, state

TABLES = {"gold.pipeline_runs": runs, "gold.ingest_runs": pd.DataFrame({"run_id": ["r1"], "docs_processed": [0]}),
          "gold.dq_results": dq, "gold.answer_eval": ans, "gold.access_eval": acc}
data.load_index = fake_index
data.read_table = lambda name: TABLES[name]

def kinds(out): return [o[0] for o in out]

# 1. gate: wrong access -> stop; correct code -> rerun
out, st = run_app(authed=False, press=())
assert "StopApp" in kinds(out) and "title" in kinds(out)
out, st = run_app(authed=False, press=("Enter",))
assert "Rerun" in kinds(out) and st.get("authed") is True

# 2. ask as employee: answer shown, only sources the employee may see
CHAT_TEXT["v"] = "It is $180 per night [1]."
out, st = run_app(role="employee", question="what is the cap?", press=("Ask",))
assert "error" not in kinds(out), out
md = [o for o in out if o[0] == "markdown"][0]
assert "\\$180" in md[1][0], "dollar signs must be escaped"
assert st["asked"] == 1
for o in out:
    if o[0] == "dataframe":
        assert set(o[1][0]["access level"]) <= {"public", "internal"}, "employee saw confidential source"

# 3. session limit
out, st = run_app(question="x", press=("Ask",), session={"asked": 2})
assert any(o[0] == "warning" and "Session limit" in o[1][0] for o in out)

# 4. daily limit
os.environ["STATE_PATH"] = os.path.join(tempfile.mkdtemp(), "u.json")
for _ in range(3): limits.consume(3)
out, st = run_app(question="x", press=("Ask",))
assert any(o[0] == "warning" and "daily" in o[1][0] for o in out)

# 5. refusal and flags rendering
os.environ["STATE_PATH"] = os.path.join(tempfile.mkdtemp(), "u2.json")
CHAT_TEXT["v"] = "I can't find that in the documents."
out, st = run_app(question="ceo colour?", press=("Ask",))
assert "info" in kinds(out) and "error" not in kinds(out)
CHAT_TEXT["v"] = "No citation here."
out, st = run_app(question="x?", press=("Ask",))
assert any(o[0] == "warning" and "no_citation" in o[1][0] for o in out)

# 6. admin page renders every section
out, st = run_app(page="Admin", press=())
assert "error" not in kinds(out), [o for o in out if o[0] == "error"]
assert kinds(out).count("dataframe") == 6, kinds(out).count("dataframe")

print("all app tests passed")
