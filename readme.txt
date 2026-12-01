для работы gpu запускать лучше linux
wsl -d Ubuntu
cd /mnt/d/beet-segmentation/shugarbeet-demo
запуск в conda
conda activate tf_gpu_sam

для win
создать env
python -m venv .venv
активировать
.venv\Scripts\activate
создаем список используемых либ
pip freeze > requirements.txt
активация если нужно
pip install -r requirements.txt


