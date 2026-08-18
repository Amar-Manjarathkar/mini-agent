from app.tools.calculator import calculate


def main():
    tests = [
        "25 * 45",
        "100 / 4",
        "(10 + 5) * 2",
        "2 ** 10",
    ]

    for expression in tests:
        result = calculate(expression)

        print(f"{expression} = {result}")


if __name__ == "__main__":
    main()