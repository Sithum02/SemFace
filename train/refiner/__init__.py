"""Job T2: distil GAGAvatar's StyleUNet refiner into a fast student
(semface/render/fast_refiner.py). See README.md in this folder.

    python -m train.refiner.train --steps 300 --batch 2 --out weights/refiner/student.pt
    python -m train.refiner.evaluate --student weights/refiner/student.pt --refs held_out.jpg
"""
