# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = _build

# Ensure we're using Python 3.10+ (requires conda py310 environment to be activated)
PYTHON_VERSION_CHECK := $(shell python -c "import sys; print('ok' if sys.version_info >= (3, 10) else 'old')")

ifeq ($(PYTHON_VERSION_CHECK), old)
    $(warning Warning: profuse requires Python 3.10+. Please activate the py310 conda environment: conda activate py310)
endif

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
