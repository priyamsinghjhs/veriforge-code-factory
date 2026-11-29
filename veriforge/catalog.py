"""Hand-verified golden tasks over BASE_SHOP_REPO.

They serve three purposes: an offline demo that needs no model, a calibration set
(known-good bundles must be VERIFIED, known-bad ones REJECTED), and the baseline
the evidence report measures variation against.
"""
from typing import Dict, List

from veriforge.engine import (
    AcceptanceCriterion, BASE_SHOP_REPO, TaskPatch, TaskSpec, generate_bundle,
)

CRITERION_HELPER = '''
def criterion(cid):
    def decorator(fn):
        fn._criterion_id = cid
        return fn
    return decorator
'''

CART_HEAD = '''from typing import Dict, Optional
from shop.models import CartItem, Product
'''


def _spec(task_id, title, category, problem, modules, criteria) -> TaskSpec:
    return TaskSpec(
        task_id=task_id, title=title, category=category, problem_statement=problem,
        acceptance_criteria=[AcceptanceCriterion(c, d) for c, d in criteria],
        target_modules=modules,
    )


# ---------------------------------------------------------------- VF-002 sales tax
TAX_SPEC = _spec(
    "VF-002", "Region-aware sales tax with exempt SKUs", "tax-compliance",
    "Add TaxPolicy to shop/tax.py and ShoppingCart.apply_tax()/tax() so totals include sales tax.",
    ["shop/tax.py", "shop/cart.py"],
    [("AC-1", "Tax is rate percent of the non-exempt subtotal, rounded to 2 decimals."),
     ("AC-2", "SKUs listed as exempt contribute no tax."),
     ("AC-3", "A negative tax rate raises ValueError."),
     ("AC-4", "total() equals subtotal plus tax once a policy is applied.")],
)
TAX_TESTS = {"tests/test_tax.py": (
    "import unittest\nfrom shop.models import Product\nfrom shop.cart import ShoppingCart\n"
    "from shop.tax import TaxPolicy\n" + CRITERION_HELPER + '''
class TestTax(unittest.TestCase):
    def setUp(self):
        self.cart = ShoppingCart()
        self.book = Product('B-1', 'Book', 10.0)
        self.pen = Product('P-1', 'Pen', 3.33)

    @criterion('AC-1')
    def test_rounded_tax(self):
        self.cart.add_item(self.pen, 3)
        self.cart.apply_tax(TaxPolicy(7.5))
        self.assertEqual(self.cart.tax(), 0.75)

    @criterion('AC-2')
    def test_exempt_skus(self):
        self.cart.add_item(self.book, 2)
        self.cart.add_item(self.pen, 1)
        self.cart.apply_tax(TaxPolicy(10.0, exempt_skus=frozenset({'B-1'})))
        self.assertEqual(self.cart.tax(), 0.33)

    @criterion('AC-3')
    def test_negative_rate(self):
        with self.assertRaises(ValueError):
            TaxPolicy(-1.0)

    @criterion('AC-4')
    def test_total_includes_tax(self):
        self.cart.add_item(self.book, 1)
        self.cart.apply_tax(TaxPolicy(20.0))
        self.assertEqual(self.cart.total(), 12.0)
        self.assertEqual(ShoppingCart().total(), 0.0)
''')}
TAX_SOLUTION = {
    "shop/tax.py": '''from dataclasses import dataclass
from typing import FrozenSet


@dataclass(frozen=True)
class TaxPolicy:
    rate: float
    exempt_skus: FrozenSet[str] = frozenset()

    def __post_init__(self):
        if self.rate < 0:
            raise ValueError('Tax rate cannot be negative')
''',
    "shop/cart.py": CART_HEAD + '''from shop.tax import TaxPolicy


class ShoppingCart:
    def __init__(self) -> None:
        self._items: Dict[str, CartItem] = {}
        self._tax_policy: Optional[TaxPolicy] = None

    def add_item(self, product: Product, quantity: int = 1) -> None:
        if quantity <= 0:
            raise ValueError('Quantity must be positive')
        if product.sku in self._items:
            self._items[product.sku].quantity += quantity
        else:
            self._items[product.sku] = CartItem(product=product, quantity=quantity)

    def remove_item(self, sku: str) -> None:
        self._items.pop(sku, None)

    def apply_tax(self, policy: TaxPolicy) -> None:
        self._tax_policy = policy

    def subtotal(self) -> float:
        return round(sum(item.line_total() for item in self._items.values()), 2)

    def tax(self) -> float:
        if self._tax_policy is None:
            return 0.0
        taxable = sum(
            item.line_total() for sku, item in self._items.items()
            if sku not in self._tax_policy.exempt_skus
        )
        return round(taxable * self._tax_policy.rate / 100.0, 2)

    def total(self) -> float:
        return round(self.subtotal() + self.tax(), 2)
'''}

# ---------------------------------------------------------------- VF-003 inventory
INV_SPEC = _spec(
    "VF-003", "Stock-limited carts", "inventory-constraints",
    "Add Inventory and OutOfStockError to shop/inventory.py; ShoppingCart accepts an optional inventory and enforces it in add_item().",
    ["shop/inventory.py", "shop/cart.py"],
    [("AC-1", "Adding a quantity within available stock succeeds."),
     ("AC-2", "Adding more than available stock raises OutOfStockError, a ValueError subclass."),
     ("AC-3", "Repeated adds of one SKU are checked cumulatively against stock."),
     ("AC-4", "A SKU missing from the inventory counts as zero stock.")],
)
INV_TESTS = {"tests/test_inventory.py": (
    "import unittest\nfrom shop.models import Product\nfrom shop.cart import ShoppingCart\n"
    "from shop.inventory import Inventory, OutOfStockError\n" + CRITERION_HELPER + '''
class TestInventory(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory({'SKU-1': 3})
        self.cart = ShoppingCart(inventory=self.inv)
        self.item = Product('SKU-1', 'Widget', 5.0)

    @criterion('AC-1')
    def test_within_stock(self):
        self.cart.add_item(self.item, 3)
        self.assertEqual(self.cart.subtotal(), 15.0)

    @criterion('AC-2')
    def test_over_stock(self):
        with self.assertRaises(OutOfStockError):
            self.cart.add_item(self.item, 4)
        self.assertTrue(issubclass(OutOfStockError, ValueError))

    @criterion('AC-3')
    def test_cumulative(self):
        self.cart.add_item(self.item, 2)
        with self.assertRaises(OutOfStockError):
            self.cart.add_item(self.item, 2)
        self.cart.add_item(self.item, 1)
        self.assertEqual(self.cart.subtotal(), 15.0)

    @criterion('AC-4')
    def test_unknown_sku(self):
        with self.assertRaises(OutOfStockError):
            self.cart.add_item(Product('GHOST', 'Ghost', 1.0), 1)
''')}
INV_SOLUTION = {
    "shop/inventory.py": '''from typing import Dict


class OutOfStockError(ValueError):
    pass


class Inventory:
    def __init__(self, stock: Dict[str, int]) -> None:
        self._stock = dict(stock)

    def available(self, sku: str) -> int:
        return self._stock.get(sku, 0)
''',
    "shop/cart.py": CART_HEAD + '''from shop.inventory import Inventory, OutOfStockError


class ShoppingCart:
    def __init__(self, inventory: Optional[Inventory] = None) -> None:
        self._items: Dict[str, CartItem] = {}
        self._inventory = inventory

    def add_item(self, product: Product, quantity: int = 1) -> None:
        if quantity <= 0:
            raise ValueError('Quantity must be positive')
        already = self._items[product.sku].quantity if product.sku in self._items else 0
        if self._inventory is not None and already + quantity > self._inventory.available(product.sku):
            raise OutOfStockError(f'Insufficient stock for {product.sku}')
        if product.sku in self._items:
            self._items[product.sku].quantity += quantity
        else:
            self._items[product.sku] = CartItem(product=product, quantity=quantity)

    def remove_item(self, sku: str) -> None:
        self._items.pop(sku, None)

    def subtotal(self) -> float:
        return round(sum(item.line_total() for item in self._items.values()), 2)

    def total(self) -> float:
        return self.subtotal()
'''}

# ---------------------------------------------------------------- VF-004 bulk pricing
BULK_SPEC = _spec(
    "VF-004", "Tiered bulk pricing per SKU", "pricing-rules",
    "Add ShoppingCart.set_bulk_pricing(sku, tiers) where tiers is a list of (min_qty, unit_price); line totals use the best matching tier.",
    ["shop/cart.py"],
    [("AC-1", "A line uses the unit price of the highest tier whose min_qty does not exceed the quantity."),
     ("AC-2", "Quantities below the lowest tier use the product's base price."),
     ("AC-3", "Tiers whose unit price rises as min_qty grows raise ValueError."),
     ("AC-4", "Subtotal sums tiered and non-tiered lines together.")],
)
BULK_TESTS = {"tests/test_bulk.py": (
    "import unittest\nfrom shop.models import Product\nfrom shop.cart import ShoppingCart\n"
    + CRITERION_HELPER + '''
class TestBulk(unittest.TestCase):
    def setUp(self):
        self.cart = ShoppingCart()
        self.bolt = Product('BOLT', 'Bolt', 1.0)
        self.nut = Product('NUT', 'Nut', 2.0)
        self.cart.set_bulk_pricing('BOLT', [(10, 0.8), (100, 0.5)])

    @criterion('AC-1')
    def test_best_tier(self):
        self.cart.add_item(self.bolt, 100)
        self.assertEqual(self.cart.subtotal(), 50.0)

    @criterion('AC-2')
    def test_below_lowest_tier(self):
        self.cart.add_item(self.bolt, 9)
        self.assertEqual(self.cart.subtotal(), 9.0)

    @criterion('AC-3')
    def test_invalid_tiers(self):
        with self.assertRaises(ValueError):
            self.cart.set_bulk_pricing('BOLT', [(10, 0.5), (50, 0.9)])

    @criterion('AC-4')
    def test_mixed_lines(self):
        self.cart.add_item(self.bolt, 10)
        self.cart.add_item(self.nut, 2)
        self.assertEqual(self.cart.subtotal(), 12.0)
''')}
BULK_SOLUTION = {"shop/cart.py": CART_HEAD + '''from typing import List, Tuple


class ShoppingCart:
    def __init__(self) -> None:
        self._items: Dict[str, CartItem] = {}
        self._tiers: Dict[str, List[Tuple[int, float]]] = {}

    def set_bulk_pricing(self, sku: str, tiers: List[Tuple[int, float]]) -> None:
        ordered = sorted(tiers)
        for (_, prev_price), (_, price) in zip(ordered, ordered[1:]):
            if price > prev_price:
                raise ValueError('Tier prices must not increase with quantity')
        self._tiers[sku] = ordered

    def add_item(self, product: Product, quantity: int = 1) -> None:
        if quantity <= 0:
            raise ValueError('Quantity must be positive')
        if product.sku in self._items:
            self._items[product.sku].quantity += quantity
        else:
            self._items[product.sku] = CartItem(product=product, quantity=quantity)

    def remove_item(self, sku: str) -> None:
        self._items.pop(sku, None)

    def _line_total(self, item: CartItem) -> float:
        unit = item.product.price
        for min_qty, tier_price in self._tiers.get(item.product.sku, []):
            if item.quantity >= min_qty:
                unit = tier_price
        return round(unit * item.quantity, 2)

    def subtotal(self) -> float:
        return round(sum(self._line_total(i) for i in self._items.values()), 2)

    def total(self) -> float:
        return self.subtotal()
'''}


def golden_tasks() -> List[dict]:
    """VF-001 (discounts) comes from the engine's built-in bundle."""
    spec1, tests1, sol1, _ = generate_bundle(None)
    return [
        {"spec": spec1, "tests": tests1.files, "solution": sol1.files},
        {"spec": TAX_SPEC, "tests": TAX_TESTS, "solution": TAX_SOLUTION},
        {"spec": INV_SPEC, "tests": INV_TESTS, "solution": INV_SOLUTION},
        {"spec": BULK_SPEC, "tests": BULK_TESTS, "solution": BULK_SOLUTION},
    ]
