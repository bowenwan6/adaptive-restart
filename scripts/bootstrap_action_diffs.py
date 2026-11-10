"""Problem-clustered bootstrap of paired differences in Q between actions (v5 and lenient)."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
def load(d, arm_of):
    d = Path(d); g = {}
    for l in (d / "grades.jsonl").read_text().splitlines():
        x = json.loads(l); g[x["outcome_id"]] = x
    out = []
    for l in (d / "outcomes.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["status"] == "ok":
            out.append((r, arm_of(r), g[r["outcome_id"]]))
    return out
states = {}
for l in Path(sys.argv[3]).read_text().splitlines():
    s = json.loads(l); states[s["state_id"]] = (s["problem_id"], s["spent_tokens"])
rows = load(sys.argv[1], lambda r: "informed" if r["action"] == "restart" else r["action"]) + \
       load(sys.argv[2], lambda r: "fresh")
for col in ("correct", "correct_lenient"):
    q = defaultdict(lambda: defaultdict(list))   # (finish, spent, problem, state) -> arm -> outcomes
    for r, arm, g in rows:
        fins = ("answer_now", "think_to_budget") if r["action"] == "stop" else (r["finish"],)
        pid, sp = states[r["state_id"]]
        for f in fins:
            q[(f, sp, pid, r["state_id"])][arm].append(bool(g[col]))
    print(f"== {col}")
    for f in ("answer_now", "think_to_budget"):
        for sp in (512, 1024, 2048):
            for a, b in (("informed", "continue"), ("informed", "fresh"), ("informed", "stop"), ("continue", "stop")):
                by_p = defaultdict(list)
                for (ff, s2, pid, sid), v in q.items():
                    if ff == f and s2 == sp and a in v and b in v:
                        by_p[pid].append(sum(v[a]) / len(v[a]) - sum(v[b]) / len(v[b]))
                ps = list(by_p); flat = [x for p in ps for x in by_p[p]]
                m = sum(flat) / len(flat)
                rng = random.Random(0); boots = []
                for _ in range(2000):
                    xs = [x for p in (rng.choice(ps) for _ in ps) for x in by_p[p]]
                    boots.append(sum(xs) / len(xs))
                boots.sort()
                print(f"  {f:15} spent={sp:4} {a}-{b:8} {m:+.3f}  95% CI [{boots[50]:+.3f}, {boots[1949]:+.3f}]  problems={len(ps)}")
