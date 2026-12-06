"""Gọi Kaggle CLI qua proxy tiêm token.

Kaggle CLI 2.x xác thực bằng cách gửi token trong BODY của IntrospectToken, nên
proxy (chỉ thay header Authorization) không thay được. Wrapper này bỏ qua bước
introspect và lấy username từ biến KAGGLE_USERNAME; mọi request khác vẫn mang
header `Authorization: Bearer <token>` mà proxy thay bằng token thật.
Dùng: KAGGLE_USERNAME=<user> python kaggle/kaggle_cli.py kernels status <user>/<slug>
"""
import os, sys
os.environ.setdefault("KAGGLE_API_TOKEN", "proxy-injected")  # placeholder, proxy thay thế
from kaggle.api import kaggle_api_extended as ext
ext.KaggleApi._introspect_token = lambda self, tok: os.environ.get("KAGGLE_USERNAME", "unknown")
from kaggle.cli import main
sys.exit(main())
