def is_in_stock(available: int, requested: int) -> bool:
    return requested > 0 and available >= requested
