import copy
import random
from typing import Tuple

from veriforge.engine import (
    BASE_SHOP_REPO,
    AcceptanceCriterion,
    TaskPatch,
    TaskSpec,
    VeriForgeValidator,
    generate_bundle,
)

CODE_CHALLENGE_CHOICES = (
    "Pick from seed",
    "Promotional discount codes",
    "Reject unknown cart items",
    "Reject non-positive product prices",
)


def _criterion_decorator() -> str:
    return (
        "def criterion(cid):\n"
        "    def decorate(test):\n"
        "        test._criterion_id = cid\n"
        "        return test\n"
        "    return decorate\n\n"
    )


def _unknown_item_challenge(seed: int) -> Tuple[TaskSpec, TaskPatch, TaskPatch]:
    spec = TaskSpec(
        task_id=f"CODE-UNKNOWN-ITEM-{seed}",
        title="Reject attempts to remove unknown cart items",
        category="cart-validation",
        problem_statement=(
            "Update ShoppingCart.remove_item so it raises KeyError when the requested "
            "SKU is not in the cart, while continuing to remove existing items."
        ),
        acceptance_criteria=[
            AcceptanceCriterion("AC-1", "Removing an item in the cart removes it."),
            AcceptanceCriterion("AC-2", "Removing an unknown SKU raises KeyError."),
        ],
        target_modules=["shop/cart.py"],
    )
    test_code = (
        "import unittest\n"
        "from shop.models import Product\n"
        "from shop.cart import ShoppingCart\n\n"
        + _criterion_decorator()
        + "class TestUnknownItemRemoval(unittest.TestCase):\n"
        "    def setUp(self):\n"
        "        self.cart = ShoppingCart()\n"
        "        self.product = Product('SKU-1', 'Keyboard', 50.0)\n"
        "        self.cart.add_item(self.product)\n\n"
        "    @criterion('AC-1')\n"
        "    def test_existing_item_is_removed(self):\n"
        "        self.cart.remove_item('SKU-1')\n"
        "        self.assertEqual(self.cart.subtotal(), 0.0)\n\n"
        "    @criterion('AC-2')\n"
        "    def test_unknown_item_raises_key_error(self):\n"
        "        with self.assertRaises(KeyError):\n"
        "            self.cart.remove_item('MISSING')\n"
    )
    original = "        self._items.pop(sku, None)\n"
    replacement = (
        "        if sku not in self._items:\n"
        "            raise KeyError(sku)\n"
        "        self._items.pop(sku)\n"
    )
    solution_code = BASE_SHOP_REPO["shop/cart.py"].replace(original, replacement)
    if solution_code == BASE_SHOP_REPO["shop/cart.py"]:
        raise ValueError("The cart fixture no longer contains the expected remove_item code.")
    return (
        spec,
        TaskPatch({"shop/cart.py": solution_code}),
        TaskPatch({"tests/test_unknown_item_removal.py": test_code}),
    )


def _price_validation_challenge(seed: int) -> Tuple[TaskSpec, TaskPatch, TaskPatch]:
    spec = TaskSpec(
        task_id=f"CODE-PRICE-VALIDATION-{seed}",
        title="Reject products with non-positive prices",
        category="cart-validation",
        problem_statement=(
            "Update ShoppingCart.add_item to raise ValueError for products priced at "
            "zero or below without changing its positive-quantity validation."
        ),
        acceptance_criteria=[
            AcceptanceCriterion("AC-1", "A product with a positive price can be added."),
            AcceptanceCriterion("AC-2", "A zero or negative product price raises ValueError."),
            AcceptanceCriterion("AC-3", "A non-positive quantity still raises ValueError."),
        ],
        target_modules=["shop/cart.py"],
    )
    test_code = (
        "import unittest\n"
        "from shop.models import Product\n"
        "from shop.cart import ShoppingCart\n\n"
        + _criterion_decorator()
        + "class TestProductPriceValidation(unittest.TestCase):\n"
        "    @criterion('AC-1')\n"
        "    def test_positive_price_is_accepted(self):\n"
        "        cart = ShoppingCart()\n"
        "        cart.add_item(Product('SKU-1', 'Keyboard', 50.0))\n"
        "        self.assertEqual(cart.subtotal(), 50.0)\n\n"
        "    @criterion('AC-2')\n"
        "    def test_zero_and_negative_prices_are_rejected(self):\n"
        "        for price in (0.0, -1.0):\n"
        "            with self.subTest(price=price):\n"
        "                with self.assertRaises(ValueError):\n"
        "                    ShoppingCart().add_item(Product('SKU-1', 'Item', price))\n\n"
        "    @criterion('AC-3')\n"
        "    def test_non_positive_quantity_is_still_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            ShoppingCart().add_item(Product('SKU-1', 'Item', 10.0), 0)\n"
    )
    original = (
        "        if quantity <= 0:\n"
        "            raise ValueError('Quantity must be positive')\n"
    )
    replacement = (
        "        if quantity <= 0:\n"
        "            raise ValueError('Quantity must be positive')\n"
        "        if product.price <= 0:\n"
        "            raise ValueError('Product price must be positive')\n"
    )
    solution_code = BASE_SHOP_REPO["shop/cart.py"].replace(original, replacement)
    if solution_code == BASE_SHOP_REPO["shop/cart.py"]:
        raise ValueError("The cart fixture no longer contains the expected add_item code.")
    return (
        spec,
        TaskPatch({"shop/cart.py": solution_code}),
        TaskPatch({"tests/test_product_price_validation.py": test_code}),
    )


def _discount_challenge(seed: int) -> Tuple[TaskSpec, TaskPatch, TaskPatch]:
    spec, tests, solution, _ = generate_bundle()
    spec = copy.deepcopy(spec)
    spec.task_id = f"CODE-DISCOUNT-{seed}"
    return spec, solution, tests


def run_code_challenge(challenge: str, seed: int) -> dict:
    """Build and execute one trusted, deterministic coding-challenge fixture."""
    challenge_builders = {
        "Promotional discount codes": _discount_challenge,
        "Reject unknown cart items": _unknown_item_challenge,
        "Reject non-positive product prices": _price_validation_challenge,
    }
    if challenge == "Pick from seed":
        choices = tuple(challenge_builders)
        challenge = random.Random(seed).choice(choices)
    try:
        builder = challenge_builders[challenge]
    except KeyError as exc:
        raise ValueError(f"Unknown coding challenge: {challenge}") from exc

    spec, solution, tests = builder(seed)
    audit = VeriForgeValidator(BASE_SHOP_REPO, repeat_runs=3).audit(
        spec, tests, solution, novelty_score=1.0
    )
    return {
        "task_spec": {
            "task_id": spec.task_id,
            "title": spec.title,
            "category": spec.category,
            "problem_statement": spec.problem_statement,
            "acceptance_criteria": [
                {"id": criterion.cid, "description": criterion.description}
                for criterion in spec.acceptance_criteria
            ],
            "target_modules": spec.target_modules,
        },
        "audit": {
            "status": audit.status,
            "overall_faithfulness": audit.overall_faithfulness,
            "symbol_grounding_rate": audit.symbol_grounding_rate,
            "criteria_traceability_rate": audit.criteria_traceability_rate,
            "fail_to_pass_verified": audit.fail_to_pass_verified,
            "pass_to_pass_verified": audit.pass_to_pass_verified,
            "repeatability_rate": audit.repeatability_rate,
            "mutation_kill_rate": audit.mutation_kill_rate,
            "diagnostics": audit.diagnostics,
        },
        "reference_solution": solution.files,
        "tests": tests.files,
    }
