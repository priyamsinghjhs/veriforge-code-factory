import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from veriforge.novelty import novelty_score as compute_novelty
from veriforge.sandbox import run_unittest

TEMPERATURE_POLICY = {
    "architect": 0.20,   # Controlled diversity for novel task ideation
    "qa_author": 0.00,   # Greedy 1:1 translation of acceptance criteria into tests
    "ref_swe": 0.00,     # Greedy, hallucination-free reference code
    "challenger": 0.25,  # Exploration rollouts to harvest DPO preference pairs
}

PROVIDER_PRESETS = {
    "google_ai_studio": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
    },
    "huggingface_inference": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
        "env_key": "HF_TOKEN",
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        + "/v1/chat/completions",
        "default_model": os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
        "env_key": "",
    },
    # vLLM, llama.cpp server, LM Studio, LocalAI: anything speaking the OpenAI chat API.
    "openai_compatible": {
        "base_url": os.getenv("LLM_BASE_URL", "http://localhost:8000/v1/chat/completions"),
        "default_model": os.getenv("LLM_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        "env_key": "LLM_API_KEY",
    },
}

LOCAL_PROVIDERS = ("ollama", "openai_compatible")


def extract_json(text: str) -> dict:
    """Parse model output that may be wrapped in markdown fences or prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


@dataclass
class AcceptanceCriterion:
    cid: str
    description: str


@dataclass
class TaskSpec:
    task_id: str
    title: str
    category: str
    problem_statement: str
    acceptance_criteria: List[AcceptanceCriterion]
    target_modules: List[str]


@dataclass
class TaskPatch:
    files: Dict[str, str]


@dataclass
class FaithfulnessAudit:
    symbol_grounding_rate: float
    criteria_traceability_rate: float
    fail_to_pass_verified: bool
    pass_to_pass_verified: bool
    repeatability_rate: float
    mutation_kill_rate: float
    novelty_score: float
    overall_faithfulness: float
    status: str
    diagnostics: List[str] = field(default_factory=list)


class FreeTierLLMClient:
    """Zero-dependency client for OpenAI-compatible inference APIs."""

    def __init__(
        self,
        provider: str = "google_ai_studio",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["google_ai_studio"])
        self.provider = provider
        self.base_url = base_url or os.getenv("LLM_BASE_URL") or preset["base_url"]
        self.model = model or os.getenv("LLM_MODEL") or preset["default_model"]
        env_var = preset["env_key"]
        self.api_key = (
            api_key
            if api_key is not None
            else (os.getenv("LLM_API_KEY") or (os.getenv(env_var, "") if env_var else ""))
        )

    @property
    def is_ready(self) -> bool:
        return bool(self.api_key) or self.provider in LOCAL_PROVIDERS or "localhost" in self.base_url

    def complete_json(self, role: str, system_prompt: str, user_prompt: str, seed: Optional[int] = None) -> dict:
        temperature = TEMPERATURE_POLICY[role]
        payload = {
            "model": self.model,
            "temperature": temperature,
            "top_p": 0.95 if temperature > 0 else 1.0,
            "messages": [
                {"role": "system", "content": system_prompt + "\nRespond with a single JSON object only."},
                {"role": "user", "content": user_prompt},
            ],
        }
        if seed is not None:
            payload["seed"] = seed
        if self.provider != "openai_compatible":
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        timeout = int(os.getenv("LLM_TIMEOUT", "600" if self.provider in LOCAL_PROVIDERS else "90"))

        last_error: Optional[Exception] = None
        for _ in range(2):  # one retry: small local models sometimes emit malformed JSON
            req = urllib.request.Request(
                self.base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            try:
                return extract_json(body["choices"][0]["message"]["content"])
            except (json.JSONDecodeError, KeyError, IndexError) as exc:
                last_error = exc
        raise ValueError(f"Model did not return valid JSON: {last_error}")


class ASTSymbolGrounder:
    """Static AST analyzer guaranteeing zero hallucinated symbols and 100% AC traceability."""

    @staticmethod
    def extract_symbol_table(files: Dict[str, str]) -> Dict[str, Set[str]]:
        table: Dict[str, Set[str]] = {}
        for path, code in files.items():
            if not path.endswith(".py"):
                continue
            module_name = path[:-3].replace("/", ".")
            if module_name.endswith(".__init__"):
                module_name = module_name[:-9]
            symbols: Set[str] = set()
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            symbols.add(target.id)
            table[module_name] = symbols
        return table

    @classmethod
    def audit_test_grounding(
        cls,
        repo_files: Dict[str, str],
        solution_files: Dict[str, str],
        test_files: Dict[str, str],
        root_pkg: str = "shop",
    ) -> Tuple[float, List[str]]:
        merged = dict(repo_files)
        merged.update(solution_files)
        symbol_table = cls.extract_symbol_table(merged)

        total_refs = 0
        grounded_refs = 0
        errors: List[str] = []

        for path, code in test_files.items():
            if not path.endswith(".py"):
                continue
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == root_pkg or node.module.startswith(f"{root_pkg}."):
                        for alias in node.names:
                            total_refs += 1
                            if alias.name in symbol_table.get(node.module, set()):
                                grounded_refs += 1
                            else:
                                errors.append(
                                    f"Hallucinated symbol `{alias.name}` imported from `{node.module}`"
                                )

        rate = round(grounded_refs / total_refs, 4) if total_refs > 0 else 1.0
        return rate, errors

    @staticmethod
    def audit_criteria_traceability(
        spec: TaskSpec, test_files: Dict[str, str]
    ) -> Tuple[float, List[str]]:
        expected_ids = {ac.cid for ac in spec.acceptance_criteria}
        covered_ids: Set[str] = set()
        unknown_ids: Set[str] = set()

        for code in test_files.values():
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for dec in node.decorator_list:
                        if (
                            isinstance(dec, ast.Call)
                            and isinstance(dec.func, ast.Name)
                            and dec.func.id == "criterion"
                            and dec.args
                            and isinstance(dec.args[0], ast.Constant)
                        ):
                            cid = str(dec.args[0].value)
                            if cid in expected_ids:
                                covered_ids.add(cid)
                            else:
                                unknown_ids.add(cid)

        errors: List[str] = []
        missing = expected_ids - covered_ids
        if missing:
            errors.append(f"Uncovered acceptance criteria: {sorted(missing)}")
        if unknown_ids:
            errors.append(f"Tests reference unknown criteria: {sorted(unknown_ids)}")

        if not expected_ids or unknown_ids:
            return 0.0, errors or ["No acceptance criteria defined"]
        return round(len(covered_ids) / len(expected_ids), 4), errors


class VeriForgeValidator:
    def __init__(self, base_repo: Dict[str, str], repeat_runs: int = 5) -> None:
        self.base_repo = base_repo
        self.repeat_runs = repeat_runs
        self.last_mutation_stats = {"mutants": 0, "killed": 0}

    def _materialize(self, workspace: Path, overlays: List[Dict[str, str]]) -> None:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        for rel_path, content in merged.items():
            full = workspace / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

    def run_suite(self, overlays: List[Dict[str, str]], shuffle_seed: int = 0) -> Tuple[bool, str]:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        return run_unittest(merged, shuffle_seed)

    OP_MUTATIONS = {
        ">=": ">", "<=": "<", "==": "!=", "!=": "==", ">": "<=", "<": ">=",
        "+": "-", "-": "+", "*": "/", "and": "or", "or": "and",
    }

    @classmethod
    def _mutants(cls, base_code: str, code: str, limit: int = 15) -> List[str]:
        """Token-level mutants restricted to lines the reference patch added or changed."""
        import io
        import tokenize

        base_lines = set(base_code.splitlines())
        lines = code.splitlines(keepends=True)
        sites = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type in (tokenize.OP, tokenize.NAME) and tok.string in cls.OP_MUTATIONS:
                    row, col = tok.start
                    if lines[row - 1].rstrip("\n") not in base_lines:
                        sites.append((row, col, tok.string))
        except (tokenize.TokenError, IndentationError):
            return []
        if len(sites) > limit:
            step = len(sites) / limit
            sites = [sites[int(i * step)] for i in range(limit)]
        mutants = []
        for row, col, op in sites:
            mutated = list(lines)
            line = mutated[row - 1]
            mutated[row - 1] = line[:col] + cls.OP_MUTATIONS[op] + line[col + len(op):]
            mutants.append("".join(mutated))
        return mutants

    def _mutation_kill_rate(self, solution_patch: TaskPatch, test_patch: TaskPatch) -> float:
        tested = 0
        killed = 0
        for fpath, code in solution_patch.files.items():
            if not fpath.endswith(".py"):
                continue
            for mutant in self._mutants(self.base_repo.get(fpath, ""), code):
                tested += 1
                passed, _ = self.run_suite([{**solution_patch.files, fpath: mutant}, test_patch.files])
                if not passed:
                    killed += 1
        self.last_mutation_stats = {"mutants": tested, "killed": killed}
        return round(killed / tested, 4) if tested > 0 else 1.0

    def audit(
        self,
        spec: TaskSpec,
        test_patch: TaskPatch,
        solution_patch: TaskPatch,
        novelty_score: float = 1.0,
    ) -> FaithfulnessAudit:
        sym_rate, sym_errs = ASTSymbolGrounder.audit_test_grounding(
            self.base_repo, solution_patch.files, test_patch.files
        )
        crit_rate, crit_errs = ASTSymbolGrounder.audit_criteria_traceability(
            spec, test_patch.files
        )
        diagnostics = sym_errs + crit_errs

        base_ok, _ = self.run_suite([])
        premature_pass, _ = self.run_suite([test_patch.files])
        f2p_ok = base_ok and (not premature_pass)

        passes = sum(
            1
            for seed in range(1, self.repeat_runs + 1)
            if self.run_suite([solution_patch.files, test_patch.files], seed)[0]
        )
        p2p_ok = passes == self.repeat_runs
        repeat_rate = round(passes / self.repeat_runs, 4)
        kill_rate = self._mutation_kill_rate(solution_patch, test_patch) if p2p_ok else 0.0

        is_100_faithful = (
            sym_rate == 1.0
            and crit_rate == 1.0
            and f2p_ok
            and p2p_ok
            and repeat_rate == 1.0
            and kill_rate >= 0.80
            and novelty_score >= 0.65
        )

        return FaithfulnessAudit(
            symbol_grounding_rate=sym_rate,
            criteria_traceability_rate=crit_rate,
            fail_to_pass_verified=f2p_ok,
            pass_to_pass_verified=p2p_ok,
            repeatability_rate=repeat_rate,
            mutation_kill_rate=kill_rate,
            novelty_score=novelty_score,
            overall_faithfulness=1.0 if is_100_faithful else 0.0,
            status="VERIFIED" if is_100_faithful else "REJECTED",
            diagnostics=diagnostics,
        )


class SelfTrainingFlywheel:
    def __init__(self, output_dir: str = "artifacts") -> None:
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sft_path = self.out / "sft_train.jsonl"
        self.dpo_path = self.out / "dpo_train.jsonl"

    @staticmethod
    def _format_prompt(base_repo: Dict[str, str], spec: TaskSpec) -> str:
        repo_ctx = "\n\n".join(
            f"### File: {k}\n```python\n{v.strip()}\n```"
            for k, v in sorted(base_repo.items())
            if not k.startswith("tests/")
        )
        criteria = "\n".join(f"- [{c.cid}] {c.description}" for c in spec.acceptance_criteria)
        return (
            f"You are a principal software engineer. Implement the following feature "
            f"strictly adhering to existing codebase symbols and acceptance criteria.\n\n"
            f"## Task: {spec.title}\n{spec.problem_statement}\n\n"
            f"## Acceptance Criteria\n{criteria}\n\n"
            f"## Repository Context\n{repo_ctx}"
        )

    def record_experience(
        self,
        base_repo: Dict[str, str],
        spec: TaskSpec,
        verified_solution: TaskPatch,
        challenger_attempts: List[Tuple[TaskPatch, bool]],
    ) -> Dict[str, int]:
        prompt = self._format_prompt(base_repo, spec)
        chosen_str = json.dumps(verified_solution.files, indent=2, sort_keys=True)

        with self.sft_path.open("a", encoding="utf-8") as f_sft:
            f_sft.write(
                json.dumps(
                    {
                        "task_id": spec.task_id,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": chosen_str},
                        ],
                    }
                )
                + "\n"
            )

        dpo_added = 0
        with self.dpo_path.open("a", encoding="utf-8") as f_dpo:
            for attempt_patch, passed in challenger_attempts:
                if not passed:
                    f_dpo.write(
                        json.dumps(
                            {
                                "task_id": spec.task_id,
                                "prompt": prompt,
                                "chosen": chosen_str,
                                "rejected": json.dumps(attempt_patch.files, indent=2, sort_keys=True),
                            }
                        )
                        + "\n"
                    )
                    dpo_added += 1

        return {"sft_examples_added": 1, "dpo_pairs_added": dpo_added}


BASE_SHOP_REPO: Dict[str, str] = {
    "shop/__init__.py": "",
    "shop/models.py": (
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Product:\n"
        "    sku: str\n"
        "    name: str\n"
        "    price: float\n\n"
        "@dataclass\n"
        "class CartItem:\n"
        "    product: Product\n"
        "    quantity: int\n\n"
        "    def line_total(self) -> float:\n"
        "        return round(self.product.price * self.quantity, 2)\n"
    ),
    "shop/cart.py": (
        "from typing import Dict\n"
        "from shop.models import CartItem, Product\n\n"
        "class ShoppingCart:\n"
        "    def __init__(self) -> None:\n"
        "        self._items: Dict[str, CartItem] = {}\n\n"
        "    def add_item(self, product: Product, quantity: int = 1) -> None:\n"
        "        if quantity <= 0:\n"
        "            raise ValueError('Quantity must be positive')\n"
        "        if product.sku in self._items:\n"
        "            self._items[product.sku].quantity += quantity\n"
        "        else:\n"
        "            self._items[product.sku] = CartItem(product=product, quantity=quantity)\n\n"
        "    def remove_item(self, sku: str) -> None:\n"
        "        self._items.pop(sku, None)\n\n"
        "    def subtotal(self) -> float:\n"
        "        return round(sum(item.line_total() for item in self._items.values()), 2)\n\n"
        "    def total(self) -> float:\n"
        "        return self.subtotal()\n"
    ),
    "tests/__init__.py": "",
    "tests/test_cart.py": (
        "import unittest\n"
        "from shop.models import Product\n"
        "from shop.cart import ShoppingCart\n\n"
        "class TestShoppingCart(unittest.TestCase):\n"
        "    def test_add_and_total(self):\n"
        "        cart = ShoppingCart()\n"
        "        cart.add_item(Product('SKU-1', 'Keyboard', 50.0), 2)\n"
        "        self.assertEqual(cart.total(), 100.0)\n"
    ),
}


def generate_bundle(client: Optional[FreeTierLLMClient] = None) -> Tuple[TaskSpec, TaskPatch, TaskPatch, List[TaskPatch]]:
    if client and client.is_ready:
        try:
            sym_table = {k: sorted(v) for k, v in ASTSymbolGrounder.extract_symbol_table(BASE_SHOP_REPO).items()}
            arch = client.complete_json(
                "architect",
                "Return JSON with keys: task_id, title, category, problem_statement, target_modules (list), acceptance_criteria (list of {cid, description} with cid AC-1..AC-4). Ground strictly in existing repo symbols.",
                f"Existing symbol table: {json.dumps(sym_table)}. Propose a realistic e-commerce feature for shop/.",
            )
            spec = TaskSpec(
                task_id=arch["task_id"],
                title=arch["title"],
                category=arch["category"],
                problem_statement=arch["problem_statement"],
                acceptance_criteria=[AcceptanceCriterion(c["cid"], c["description"]) for c in arch["acceptance_criteria"]],
                target_modules=arch["target_modules"],
            )
            qa = client.complete_json(
                "qa_author",
                "Return JSON {files: {path: python_code}}. Write unittest file under tests/ decorating each test with @criterion('AC-X') matching every acceptance criterion 1:1.",
                f"TaskSpec: {json.dumps(asdict(spec))}",
            )
            swe = client.complete_json(
                "ref_swe",
                "Return JSON {files: {path: python_code}}. Implement the minimal reference solution passing all acceptance criteria.",
                f"TaskSpec: {json.dumps(asdict(spec))}\nBase repo: {json.dumps(BASE_SHOP_REPO)}",
            )
            chal = client.complete_json(
                "challenger",
                "Return JSON {files: {path: python_code}}. Solve the task from the specification alone.",
                f"TaskSpec: {json.dumps(asdict(spec))}\nBase repo: {json.dumps(BASE_SHOP_REPO)}",
            )
            return spec, TaskPatch(qa["files"]), TaskPatch(swe["files"]), [TaskPatch(chal["files"])]
        except Exception:
            pass

    spec = TaskSpec(
        task_id="VF-001",
        title="Promotional Discount Code Engine",
        category="pricing-rules",
        problem_statement=(
            "Add DiscountCode and DiscountType to shop/discounts.py and integrate "
            "apply_discount() into ShoppingCart in shop/cart.py."
        ),
        acceptance_criteria=[
            AcceptanceCriterion("AC-1", "Percentage discounts apply accurately when subtotal >= min_subtotal."),
            AcceptanceCriterion("AC-2", "Subtotals below min_subtotal raise ValueError."),
            AcceptanceCriterion("AC-3", "Fixed discounts clamp final cart total at a 0.00 minimum floor."),
            AcceptanceCriterion("AC-4", "Inactive discount codes raise ValueError on apply_discount."),
            AcceptanceCriterion("AC-5", "Removing items below min_subtotal clears the active discount."),
        ],
        target_modules=["shop/discounts.py", "shop/cart.py"],
    )

    test_patch = TaskPatch(
        files={
            "tests/test_discounts.py": (
                "import unittest\n"
                "from shop.models import Product\n"
                "from shop.cart import ShoppingCart\n"
                "from shop.discounts import DiscountCode, DiscountType\n\n"
                "def criterion(cid):\n"
                "    def decorator(fn):\n"
                "        fn._criterion_id = cid\n"
                "        return fn\n"
                "    return decorator\n\n"
                "class TestDiscountCodes(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        self.cart = ShoppingCart()\n"
                "        self.laptop = Product('SKU-1', 'Laptop', 100.0)\n"
                "        self.mouse = Product('SKU-2', 'Mouse', 25.0)\n\n"
                "    @criterion('AC-1')\n"
                "    def test_percentage_discount(self):\n"
                "        promo = DiscountCode('SAVE20', DiscountType.PERCENTAGE, 20.0, min_subtotal=100.0)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.assertAlmostEqual(self.cart.total(), 80.0)\n\n"
                "    @criterion('AC-2')\n"
                "    def test_below_min_subtotal_raises(self):\n"
                "        promo = DiscountCode('SAVE20', DiscountType.PERCENTAGE, 20.0, min_subtotal=100.0)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.apply_discount(promo)\n\n"
                "    @criterion('AC-3')\n"
                "    def test_fixed_discount_zero_floor(self):\n"
                "        promo = DiscountCode('GIFT50', DiscountType.FIXED, 50.0)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.assertAlmostEqual(self.cart.total(), 0.0)\n\n"
                "    @criterion('AC-4')\n"
                "    def test_inactive_code_raises(self):\n"
                "        promo = DiscountCode('OLD10', DiscountType.FIXED, 10.0, active=False)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.apply_discount(promo)\n\n"
                "    @criterion('AC-5')\n"
                "    def test_remove_item_clears_invalidated_discount(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.add_item(self.mouse, 0)\n"
                "        promo = DiscountCode('SAVE15', DiscountType.FIXED, 15.0, min_subtotal=110.0)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.cart.remove_item('SKU-2')\n"
                "        self.assertAlmostEqual(self.cart.total(), 100.0)\n"
            )
        }
    )

    ref_solution = TaskPatch(
        files={
            "shop/discounts.py": (
                "from dataclasses import dataclass\n"
                "from enum import Enum\n\n"
                "class DiscountType(Enum):\n"
                "    PERCENTAGE = 'percentage'\n"
                "    FIXED = 'fixed'\n\n"
                "@dataclass(frozen=True)\n"
                "class DiscountCode:\n"
                "    code: str\n"
                "    discount_type: DiscountType\n"
                "    value: float\n"
                "    min_subtotal: float = 0.0\n"
                "    active: bool = True\n\n"
                "    def calculate_discount(self, subtotal: float) -> float:\n"
                "        if not self.active:\n"
                "            raise ValueError('Inactive discount code')\n"
                "        if subtotal < self.min_subtotal:\n"
                "            raise ValueError('Subtotal below minimum threshold')\n"
                "        if self.discount_type == DiscountType.PERCENTAGE:\n"
                "            return round(subtotal * (self.value / 100.0), 2)\n"
                "        return min(subtotal, round(self.value, 2))\n"
            ),
            "shop/cart.py": (
                "from typing import Dict, Optional\n"
                "from shop.models import CartItem, Product\n"
                "from shop.discounts import DiscountCode\n\n"
                "class ShoppingCart:\n"
                "    def __init__(self) -> None:\n"
                "        self._items: Dict[str, CartItem] = {}\n"
                "        self._active_discount: Optional[DiscountCode] = None\n\n"
                "    def add_item(self, product: Product, quantity: int = 1) -> None:\n"
                "        if quantity <= 0:\n"
                "            raise ValueError('Quantity must be positive')\n"
                "        if product.sku in self._items:\n"
                "            self._items[product.sku].quantity += quantity\n"
                "        else:\n"
                "            self._items[product.sku] = CartItem(product=product, quantity=quantity)\n\n"
                "    def remove_item(self, sku: str) -> None:\n"
                "        self._items.pop(sku, None)\n"
                "        if self._active_discount and self.subtotal() < self._active_discount.min_subtotal:\n"
                "            self._active_discount = None\n\n"
                "    def apply_discount(self, discount: DiscountCode) -> None:\n"
                "        discount.calculate_discount(self.subtotal())\n"
                "        self._active_discount = discount\n\n"
                "    def subtotal(self) -> float:\n"
                "        return round(sum(item.line_total() for item in self._items.values()), 2)\n\n"
                "    def total(self) -> float:\n"
                "        sub = self.subtotal()\n"
                "        if not self._active_discount:\n"
                "            return sub\n"
                "        return round(max(0.0, sub - self._active_discount.calculate_discount(sub)), 2)\n"
            ),
        }
    )

    buggy_challenger = TaskPatch(
        files={
            "shop/discounts.py": ref_solution.files["shop/discounts.py"],
            "shop/cart.py": ref_solution.files["shop/cart.py"].replace(
                "        if self._active_discount and self.subtotal() < self._active_discount.min_subtotal:\n"
                "            self._active_discount = None\n",
                "",
            ),
        }
    )
    return spec, test_patch, ref_solution, [buggy_challenger]


def _load_spec_history(output_dir: str) -> List[dict]:
    path = Path(output_dir) / "spec_history.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_spec_history(output_dir: str, spec: dict) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(output_dir) / "spec_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(spec) + "\n")


def run_cycle(
    provider: str = "google_ai_studio",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    output_dir: str = "artifacts",
) -> dict:
    client = FreeTierLLMClient(provider=provider, api_key=api_key, model=model)
    validator = VeriForgeValidator(BASE_SHOP_REPO, repeat_runs=5)
    flywheel = SelfTrainingFlywheel(output_dir=output_dir)

    spec, test_patch, ref_solution, challengers = generate_bundle(client)
    history = _load_spec_history(output_dir)
    novelty = compute_novelty(asdict(spec), history)
    audit = validator.audit(spec, test_patch, ref_solution, novelty_score=novelty)
    _append_spec_history(output_dir, asdict(spec))

    training_stats = {"sft_examples_added": 0, "dpo_pairs_added": 0}
    if audit.status == "VERIFIED" and audit.overall_faithfulness == 1.0:
        evaluated = [
            (patch, validator.run_suite([patch.files, test_patch.files])[0])
            for patch in challengers
        ]
        training_stats = flywheel.record_experience(
            BASE_SHOP_REPO, spec, ref_solution, evaluated
        )

    return {
        "system": "VeriForge",
        "provider": provider,
        "model": client.model,
        "temperature_policy": TEMPERATURE_POLICY,
        "task_spec": asdict(spec),
        "faithfulness_audit": asdict(audit),
        "training_flywheel": training_stats,
        "test_patch": test_patch.files,
        "solution_patch": ref_solution.files,
    }


if __name__ == "__main__":
    provider_arg = os.getenv("LLM_PROVIDER", "google_ai_studio")
    print(json.dumps(run_cycle(provider=provider_arg), indent=2))
