FROM harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.21.0-ubuntu22.04-dtk2604-py3.10
COPY expose_vendor_torch.py /tmp/expose_vendor_torch.py
RUN python3 -m venv --without-pip /opt/hpml-venv \
    && python3 /tmp/expose_vendor_torch.py \
    && python3 -m pip --python /opt/hpml-venv/bin/python3 install --no-cache-dir \
       -c /tmp/hpml-constraints.txt pip torch flash-attn einops transformers==4.57.3 peft==0.18.0 \
       accelerate 'numpy>=1.26,<2' 'h5py>=3.10' pywavelets pyyaml pandas tqdm \
       'huggingface_hub>=0.34' requests nltk rouge-score scikit-learn matplotlib pytest \
    && /opt/hpml-venv/bin/python3 -m pip check
ENV PATH=/opt/hpml-venv/bin:$PATH
