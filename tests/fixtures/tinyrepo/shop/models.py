class Order:
    def __init__(self, items):
        self.items = items

    def total(self):
        return sum(i.price for i in self.items)
