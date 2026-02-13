# Contributing to Serpent-SSM

Thank you for your interest in contributing to Serpent-SSM! This document provides guidelines for contributing to the project.

## 🚀 Getting Started

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/serpent-ssm.git
   cd serpent-ssm
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

## 🔧 Development Workflow

### Code Style

We use:
- **Black** for code formatting
- **isort** for import sorting
- **flake8** for linting

Format your code before committing:
```bash
black serpent_ssm/ tests/ examples/
isort serpent_ssm/ tests/ examples/
flake8 serpent_ssm/ tests/ examples/
```

### Testing

Run tests before submitting:
```bash
pytest tests/ -v
```

Add tests for new features:
```python
# tests/test_new_feature.py
def test_new_feature():
    # Your test here
    assert True
```

### Documentation

- Add docstrings to all public functions and classes
- Use Google-style docstrings
- Update README.md if adding major features

Example docstring:
```python
def my_function(arg1: int, arg2: str) -> bool:
    """
    Brief description of function.
    
    Args:
        arg1: Description of arg1
        arg2: Description of arg2
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When this happens
    """
    pass
```

## 📝 Pull Request Process

1. **Create a feature branch**
   ```bash
   git checkout -b feature/my-new-feature
   ```

2. **Make your changes**
   - Write clean, readable code
   - Add tests for new functionality
   - Update documentation

3. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: description of your changes"
   ```

   Use conventional commit messages:
   - `Add:` for new features
   - `Fix:` for bug fixes
   - `Docs:` for documentation
   - `Test:` for tests
   - `Refactor:` for refactoring

4. **Push and create PR**
   ```bash
   git push origin feature/my-new-feature
   ```
   
   Then create a pull request on GitHub with:
   - Clear description of changes
   - Link to related issues
   - Screenshots (if UI changes)

## 🎯 Areas for Contribution

### High Priority
- **Optimized CUDA kernels** for selective scan
- **Benchmarks** on more datasets
- **Documentation** improvements
- **Example notebooks** for tutorials

### Medium Priority
- **Support for different tasks** (classification, generation, etc.)
- **Pre-trained models** and checkpoints
- **Integration** with Hugging Face
- **Multi-GPU training** support

### Good First Issues
- Bug fixes
- Documentation typos
- Example improvements
- Test coverage

## 🐛 Bug Reports

Use GitHub Issues with:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Environment details (Python version, GPU, etc.)

Template:
```markdown
**Describe the bug**
A clear description...

**To Reproduce**
1. Step 1
2. Step 2
3. See error

**Expected behavior**
What should happen...

**Environment**
- OS: Ubuntu 22.04
- Python: 3.10
- PyTorch: 2.0.1
- CUDA: 11.8

**Additional context**
Any other info...
```

## 💡 Feature Requests

We welcome feature requests! Please:
- Check existing issues first
- Describe the feature clearly
- Explain the use case
- Provide examples if possible

## 📜 Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Help others learn

## 🙏 Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md
- Mentioned in release notes
- Credited in papers (for major contributions)

## 📧 Questions?

- Open a GitHub Discussion
- Join our Discord (coming soon)
- Email: team@serpent-ssm.io

Thank you for contributing! 🐍
