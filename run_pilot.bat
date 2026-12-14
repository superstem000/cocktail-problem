python train.py --model blstm --name pilot_blstm --steps 26000 --stop-at 2000 --steps-per-epoch 250 --batch 16
python train.py --model convtasnet --name pilot_convtasnet --steps 29000 --stop-at 2000 --steps-per-epoch 250 --batch 4 --amp
