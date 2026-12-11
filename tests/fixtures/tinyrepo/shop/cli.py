from shop import OrderService, price


def main():
    svc = OrderService()
    svc.place([])
    print(price(1))
