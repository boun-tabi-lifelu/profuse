#!/bin/bash

echo "Testing ProFuSE installation..."

# Test Python package
python3 -c "import profuse; print(profuse.__version__)"
if [ $? -eq 0 ]; then
    echo "✅ Package import test passed"
else
    echo "❌ Package import test failed"
    exit 1
fi

# Test CLI
profuse --help
if [ $? -eq 0 ]; then
    echo "✅ CLI test passed"
else
    echo "❌ CLI test failed"
    exit 1
fi

# Test Foldseek
echo "Testing Foldseek installation..."
echo "CPU Architecture: $(uname -m)"
echo "CPU Info:"
cat /proc/cpuinfo | grep -E 'model name|flags' | head -n 1

foldseek version
if [ $? -eq 0 ]; then
    echo "✅ Foldseek test passed"
else
    echo "❌ Foldseek test failed"
    echo "Error output:"
    foldseek version 2>&1
    exit 1
fi

echo "All tests passed! ✅" 