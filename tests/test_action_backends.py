"""The Restart action runs on each backend the controller may pass (adaptive_restart.action_backends)."""

import ast
import unittest
from types import SimpleNamespace

from adaptive_restart.action_backends import (
    END_OF_TEXT, IM_END, THINK_END, THINK_START, ChunkBackend, EngineBackend, StateBackend, action_backend,
)
from adaptive_restart.actions import ActionProtocol, run_action
from adaptive_restart.team import BF, SC, find_repo

from tests.test_actions import NEW, SharedPolicy, ToyEngine, make_state, word_ids

IDENTITY = {"model_name": "Qwen/Qwen3-14B", "model_revision": "rev", "tokenizer_fingerprint": "tok",
            "generation_signature": "gen", "enable_thinking": True}


def new_reasoning(limit, length=30):
    ids = [THINK_START] + [NEW] * length + [THINK_END] + word_ids("Final answer: 5") + [IM_END]
    return ids[:limit]


class Identity:
    model_name = IDENTITY["model_name"]
    enable_thinking = True

    def model_revision(self):
        return IDENTITY["model_revision"]

    def tokenizer_fingerprint(self):
        return IDENTITY["tokenizer_fingerprint"]

    def generation_signature(self):
        return IDENTITY["generation_signature"]


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return word_ids(text)


class StateBackendStub(Identity):
    """Shape of the Transformers backend in the self-consistency repository."""

    def __init__(self):
        self.tokenizer = WordTokenizer()
        self.calls = []

    def continue_from_state(self, state, num_samples=1, max_new_tokens=256, seed=43):
        # The same checks the real method makes before generating.
        if (state.model_name, state.model_revision, state.tokenizer_fingerprint, state.generation_signature) != (
                self.model_name, self.model_revision(), self.tokenizer_fingerprint(), self.generation_signature()):
            raise ValueError("State model identity mismatch")
        if state.finish_reason == "eos" or num_samples * max_new_tokens > state.remaining_tokens:
            raise ValueError("bad continuation")
        self.calls.append(SimpleNamespace(state=state, num_samples=num_samples, max_new_tokens=max_new_tokens,
                                          seed=seed))
        ids = new_reasoning(max_new_tokens)
        return {"generated_token_ids": [ids], "finish_reasons": ["eos" if ids[-1] == IM_END else "length"],
                "generated_tokens": [len(ids)], "latency": 0.5}


class ChunkBackendStub(Identity):
    """Shape of ``HFBackend`` in the budget-forcing repository."""

    think_end_id = THINK_END
    eos_ids = {IM_END, END_OF_TEXT}

    def __init__(self, output=None):
        self.calls, self.output = [], output

    def encode(self, text):
        return word_ids(text)

    def generate(self, prefix, limit, seed, stop_on_think_end=False, *, temperature=0.6, top_p=0.95, top_k=20,
                 suppress_tokens=()):
        self.calls.append(dict(prefix=list(prefix), limit=limit, seed=seed, stop_on_think_end=stop_on_think_end,
                               temperature=temperature, top_p=top_p, top_k=top_k))
        if self.output is not None:
            return self.output
        ids = new_reasoning(limit)
        return SimpleNamespace(ids=ids, reason="eos" if ids[-1] in self.eos_ids else "length", seconds=0.5)


class AdapterTests(unittest.TestCase):
    def test_routing(self):
        self.assertIsInstance(action_backend(StateBackendStub()), StateBackend)
        self.assertIsInstance(action_backend(ChunkBackendStub()), ChunkBackend)
        self.assertIsInstance(action_backend(ToyEngine()), EngineBackend)
        with self.assertRaises(TypeError):
            action_backend(object())

        class OtherGenerate:
            def encode(self, text):
                return word_ids(text)

            def generate(self, question, n):
                return []
        with self.assertRaises(TypeError):
            action_backend(OtherGenerate())

        class NotQwen3(ChunkBackendStub):
            def encode(self, text):
                return [5]
        with self.assertRaises(ValueError):
            action_backend(NotQwen3())

    def test_continue_from_state_backend(self):
        backend, policy = StateBackendStub(), SharedPolicy()
        state = make_state(prefix_len=1024, **IDENTITY)
        o = run_action(backend, state, shared_policy=policy, seed=9)
        call = backend.calls[0]
        view, note = call.state, len(word_ids(ActionProtocol().restart_note_head)) + 1
        self.assertEqual((call.num_samples, call.max_new_tokens, call.seed), (1, 512 - note, 9))
        self.assertEqual(view.prefix_token_ids, ())
        self.assertEqual(view.prompt_token_ids[:3], tuple(state["prompt_ids"][:3]))
        self.assertEqual(view.remaining_tokens, 512 - note)
        self.assertEqual((view.temperature, view.top_p, view.top_k), (0.6, 0.95, 20))
        self.assertEqual(o["action_stage_generated_tokens"], len(new_reasoning(10**6)))
        self.assertGreaterEqual(o["latency_sec"], 0.75)
        sent = policy.calls[0]
        self.assertIs(sent["backend"], backend)                         # the same object, not the adapter
        self.assertEqual({k: sent["state"][k] for k in IDENTITY}, IDENTITY)
        self.assertEqual(sent["state"]["prefix_ids"], new_reasoning(10**6))

    def test_chunk_backend(self):
        backend = ChunkBackendStub()
        protocol = ActionProtocol(temperature=0.7, top_p=0.9, top_k=50)
        o = run_action(backend, make_state(**IDENTITY), protocol=protocol, shared_policy=SharedPolicy(), seed=3)
        call = backend.calls[0]
        self.assertFalse(call["stop_on_think_end"])
        self.assertEqual((call["temperature"], call["top_p"], call["top_k"], call["seed"]), (0.7, 0.9, 50, 3))
        self.assertEqual(o["traces"][0]["finish_reason"], "eos")

    def test_identity_mismatch(self):
        for name in ("model_name", "model_revision", "tokenizer_fingerprint", "generation_signature"):
            for backend in (StateBackendStub(), ChunkBackendStub()):
                with self.subTest(name=name, backend=type(backend).__name__), self.assertRaises(ValueError):
                    run_action(backend, make_state(**{**IDENTITY, name: "other"}), shared_policy=SharedPolicy())

    def test_engine_sampling_must_match_the_protocol(self):
        engine = ToyEngine()
        engine.temperature, engine.top_p, engine.top_k = 0.7, 0.95, 20       # like SGLangEngine
        with self.assertRaises(ValueError):
            run_action(engine, make_state(), shared_policy=SharedPolicy())
        engine = ToyEngine()
        engine.protocol = SimpleNamespace(temperature=0.6, top_p=0.95, top_k=20)   # like VLLMEngine
        self.assertEqual(run_action(engine, make_state(), shared_policy=SharedPolicy())["status"], "ok")

    def test_invalid_backend_output(self):
        bad = (SimpleNamespace(ids=[], reason="length", seconds=0.0),
               SimpleNamespace(ids=[NEW] * 10_000, reason="length", seconds=0.0),
               SimpleNamespace(ids=[NEW, THINK_END], reason="think_end", seconds=0.0),
               SimpleNamespace(ids=[NEW, NEW], reason="eos", seconds=0.0),
               SimpleNamespace(ids=[NEW, -3], reason="length", seconds=0.0),
               SimpleNamespace(ids=[NEW, IM_END], reason="eos", seconds=-1.0))
        for output in bad:
            with self.subTest(output=output), self.assertRaises(ValueError):
                run_action(ChunkBackendStub(output), make_state(), shared_policy=SharedPolicy())


def _methods(path, class_name=None):
    """{method name: FunctionDef} of a class in a source file, read with ast (nothing is imported)."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and (class_name is None or node.name == class_name):
            methods = {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}
            if class_name or "continue_from_state" in methods:
                return node, methods
    raise AssertionError(f"class not found in {path}")


def _state_attributes(function):
    return {n.attr for n in ast.walk(function)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "state"}


@unittest.skipUnless(find_repo(SC), "self_consistency checkout not found (set SC_REPO)")
class SelfConsistencyBackendShape(unittest.TestCase):
    """The adapter calls the real Transformers backend the way its source expects."""

    def test_continue_from_state(self):
        _, methods = _methods(find_repo(SC) / "src/backends/transformers_backend.py")
        args = methods["continue_from_state"].args
        self.assertEqual([a.arg for a in args.args[:5]], ["self", "state", "num_samples", "max_new_tokens", "seed"])
        for name in ("model_revision", "tokenizer_fingerprint", "generation_signature"):
            self.assertIn(name, methods)
        backend = StateBackendStub()
        StateBackend(backend).generate([1, 2, IM_END], 5, 0, ActionProtocol().sampling())
        view = vars(backend.calls[0].state)
        read = _state_attributes(methods["continue_from_state"]) | _state_attributes(methods["_validate_state_identity"])
        self.assertLessEqual(read, set(view), "the state view lacks attributes the backend reads")
        returned = {k.value for n in ast.walk(methods["_generate_from_inputs"]) if isinstance(n, ast.Dict)
                    for k in n.keys if isinstance(k, ast.Constant)}
        self.assertLessEqual({"generated_token_ids", "finish_reasons", "latency"}, returned)


@unittest.skipUnless(find_repo(BF), "budget_forcing checkout not found (set BF_REPO)")
class BudgetForcingBackendShape(unittest.TestCase):
    def test_generate(self):
        path = find_repo(BF) / "sllm_exp/backend.py"
        _, methods = _methods(path, "HFBackend")
        args = methods["generate"].args
        self.assertEqual([a.arg for a in args.args], ["self", "prefix", "limit", "seed", "stop_on_think_end"])
        self.assertLessEqual({"temperature", "top_p", "top_k"}, {a.arg for a in args.kwonlyargs})
        self.assertIn("encode", methods)
        chunk, _ = _methods(path, "Chunk")
        fields = [n.target.id for n in chunk.body if isinstance(n, ast.AnnAssign)]
        self.assertEqual(fields, ["ids", "reason", "seconds"])


if __name__ == "__main__":
    unittest.main()
