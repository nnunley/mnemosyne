def calculate_area(length, width, unit="sq units"):
    """Calculate area of rectangle."""
    return f"{length * width} {unit}"

def calculate_perimeter(length, width):
    """Calculate perimeter of rectangle."""
    return 2 * (length + width)


def calculate_diagonal(length, width):
    """Calculate diagonal of rectangle using Pythagorean theorem."""
    import math
    return math.sqrt(length**2 + width**2)

# Test the functions
if __name__ == "__main__":
    print(f"Area: {calculate_area(5, 3)}")
    print(f"Perimeter: {calculate_perimeter(5, 3)}")
