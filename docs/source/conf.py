# Configuration file for the Sphinx documentation builder.
import os
import sys
sys.path.insert(0, os.path.abspath('../..'))

# Check Python version - profuse requires Python 3.10+
if sys.version_info < (3, 10):
    print(f"Warning: profuse requires Python 3.10+, but running on Python {sys.version_info.major}.{sys.version_info.minor}")
    print("Documentation build may fail due to unsupported syntax (e.g., union types with |)")

# Heavy or optional dependencies mocked while autodoc imports profuse (autodoc_mock_imports below).
# Sphinx's mocks can be subclassed (e.g. class X(nn.Module, ABC)) and cover submodules (graphein.protein.*);
# plain MagicMock objects in sys.modules cannot, which left those API pages empty.
MOCK_MODULES = [
    'Bio', 'Bio.SeqIO', 'Bio.Seq', 'Bio.SeqRecord',
    'torch', 'torch.nn', 'torch.nn.functional', 'torch.nn.utils', 'torch.nn.utils.rnn', 
    'torch.utils', 'torch.utils.data', 'torch.optim',
    'torch_geometric', 'torch_geometric.data', 'torch_geometric.nn', 'torch_geometric.utils',
    'graphein', 'graphein.protein', 'graphein.protein.config', 'graphein.protein.utils',
    'goatools', 'goatools.base', 'goatools.obo_parser',
    'transformers', 'datasets', 'tokenizers',
    'pytorch_lightning', 'lightning', 'lightning.pytorch',
    'fair_esm', 'accelerate', 'safetensors', 'safetensors.torch',
    'wandb', 'hydra', 'hydra.utils', 'hydra.core', 'omegaconf',
    'sklearn', 'sklearn.model_selection', 'scikit-learn'
]

html_logo = "_static/profuse-logo.png"  # Set the logo path

# Project information

project = 'profuse'
copyright = '2024, BOUN TABI'
author = 'BOUN TABI'

# The full version, including alpha/beta/rc tags
release = '0.1.0'

# General configuration
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'myst_parser',
    "sphinx_click",
    "sphinx_copybutton"
]

# Add source file parsers
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# The theme to use for HTML and HTML Help pages.
html_theme = 'furo'

# Add any paths that contain custom static files (such as style sheets)
html_static_path = ['_static']

# Intersphinx configuration
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'sklearn': ('https://scikit-learn.org/stable/', None),
}

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = True

# Autodoc settings
autodoc_mock_imports = MOCK_MODULES
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

# Suppress warnings for missing modules and docstring formatting issues
suppress_warnings = ['autodoc.import_error', 'docutils']

# MyST settings
myst_enable_extensions = [
    "colon_fence",
    "deflist",
]

# Furo theme settings
html_theme_options = {
    "sidebar_hide_name": False,
    "light_css_variables": {
        "color-brand-primary": "#2980B9",
        "color-brand-content": "#2980B9",
    },
    "dark_css_variables": {
        "color-brand-primary": "#66B3FF",
        "color-brand-content": "#66B3FF",
    },
}

# GitHub links
html_context = {
    "display_github": True,
    "github_user": "boun-tabi-lifelu",
    "github_repo": "profuse",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
