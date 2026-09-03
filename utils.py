import os
import tempfile
from PyPDF2 import PdfReader

def read_pdf(file_obj):
    reader = PdfReader(file_obj)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def save_uploaded_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name

def delete_temp_file(file_path):
    try:
        os.unlink(file_path)
    except:
        pass