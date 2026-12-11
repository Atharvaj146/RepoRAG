"""Order placement service."""
from .base import BaseRepo
from .models import Order
from . import utils
import shop.utils as u


class OrderRepo(BaseRepo):
    def save(self, obj):
        return super().save(obj)


class OrderService:
    def __init__(self):
        self.repo = OrderRepo()

    def place(self, items):
        """Create an order, persist it and return a description."""
        order = Order(items)
        self.repo.save(order)
        return self.describe(order)

    def describe(self, order):
        def inner():
            return utils.fmt_price(order.total())
        return inner()

    def audit(self):
        u.helper()
        self.persist_log()
