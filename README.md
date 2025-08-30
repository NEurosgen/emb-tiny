# EBM-Tiny

Простой учебный проект по **Energy-Based Models (EBM)** на MNIST.  
Модель учится назначать низкую энергию настоящим данным и высокую — сгенерированным негативам.

---

## Установка
```bash
git clone https://github.com/<your-repo>/ebm-tiny.git
cd ebm-tiny
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
