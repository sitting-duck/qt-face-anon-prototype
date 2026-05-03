# qt-face-anon-prototype
image processing for facial anonymization. intend to link it into Qt app

Use Python 3.8

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

pip install huggingface_hub
```

login to huggingface in your browser and create an access token at https://huggingface.com/settings/tokens

```bash
huggingface-cli login
```


run it:
```bash
$ python -m face_anon_service.cli   --input /Users/ashleytharp/Downloads/me.jpg   --output samples/output/test_anon.png   --device cpu   --steps 5   --degree 1.25

```


