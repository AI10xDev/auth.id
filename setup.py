from setuptools import setup
import os

# Read requirements from pypi_reque.txt
req_file = os.path.join(os.path.dirname(__file__), 'pypi_reque.txt')
with open(req_file) as f:
    requirements = f.read().splitlines()

setup(
    name='auth_id',
    version='0.1.0',
    py_modules=['face_verify', 'compare'],
    install_requires=requirements,
    description='Face verification package',
    author='User',
)
