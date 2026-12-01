def package_version() -> str:
    """Return installed distribution metadata, not a version guessed from the checkout."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("trtvideo")
    except PackageNotFoundError:
        return "unknown"
