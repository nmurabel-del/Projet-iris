install:
	pip install -r requirements.txt

train:
	python main.py train

evaluate:
	python main.py evaluate

predict:
	python main.py predict --features 5.1 3.5 1.4 0.2

test:
	python -m pytest -v
