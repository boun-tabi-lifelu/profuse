def check_foldseek():
    """Check if Foldseek is available in PATH."""
    import shutil
    if not shutil.which('foldseek'):
        raise RuntimeError(
            "Foldseek not found in PATH. Please install it following the instructions at:\n"
            "https://github.com/boun-tabi-lifelu/profuse#installing-foldseek"
        )