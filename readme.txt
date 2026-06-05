"
# Run the following commands in the fresh new terminal one by one.
1. Verify Python 3.11 is Installed
> py -3.11 --version

2. Create Fresh Python 3.11 Environment
> py -3.11 -m venv .venv311

3. Activate Environment
> .\.venv311\Scripts\activate

4. Upgrade pip First
> python -m pip install --upgrade pip setuptools wheel

5. Install PyTorch FIRST
> pip install torch torchvision torchaudio

6. Install Main Libraries
> pip install fastapi uvicorn pandas numpy scikit-learn scipy sentence-transformers
> pip install python-multipart jinja2 aiofiles

7. Install Your Requirements File
> pip install -r requirements.txt

8. Run The App
> uvicorn api.main:app --reload --port 8000