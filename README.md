<p align="center"><img src="assets/banner.svg" width="100%" alt="Road Segmentation on KITTI: A fully convolutional network that paints every road pixel"></p>

> *A learning project from 2018, kept for reference and no longer maintained. Newer work is on [the project map](https://sharathsrini.github.io/map/).*

Instead of a box around the road, this network decides for **every pixel** whether it is drivable road. It reuses a VGG16 image classifier as the encoder, replaces its final layers with 1×1 convolutions, and upsamples back to full resolution with skip connections so the road edges stay sharp.

### How it works

```mermaid
flowchart LR
    I["Road image"] --> V["VGG16 encoder<br/>pre-trained on ImageNet"]
    V --> L7["layer 7"] --> U1["1×1 conv<br/>upsample ×2"]
    V --> L4["layer 4"] --> K1(("+"))
    U1 --> K1 --> U2["upsample ×2"]
    V --> L3["layer 3"] --> K2(("+"))
    U2 --> K2 --> U3["upsample ×8"]
    U3 --> O(["Road / not road<br/>per pixel"])
```

| Setting | Value |
|---|---|
| Loss | Cross-entropy per pixel |
| Optimiser | Adam, learning rate 0.0001 |
| Epochs, batch size | 30, 8 |
| Speed | about 6 frames per second |

### Results

Green is what the network marked as road, on test images it never trained on.

<table>
<tr><td width="50%" align="center"><img src="runs/1527575647.275648/umm_000010.png" width="100%" alt="Multi-lane road"><br><sub>Multi-lane road</sub></td><td width="50%" align="center"><img src="runs/1527575647.275648/um_000003.png" width="100%" alt="Marked urban road"><br><sub>Marked urban road</sub></td></tr>
<tr><td width="50%" align="center"><img src="runs/1527575647.275648/umm_000020.png" width="100%" alt="Road with parked cars"><br><sub>Road with parked cars</sub></td><td width="50%" align="center"><img src="runs/1527575647.275648/um_000005.png" width="100%" alt="Narrow street"><br><sub>Narrow street</sub></td></tr>
</table>

Every test result is in [`runs/`](runs).

### Run it

```bash
git clone https://github.com/sharathsrini/Semantic-Segmentation-for-Kitti-Dataset.git
cd Semantic-Segmentation-for-Kitti-Dataset
pip install tensorflow numpy scipy tqdm
# download data_road.zip from the KITTI road benchmark into data/
python main.py
```

Built during the Udacity Self-Driving Car Engineer Nanodegree; [`helper.py`](helper.py) and the tests are Udacity's starter code.

### Credits

A project of Udacity's Self-Driving Car Engineer Nanodegree. `helper.py`, `project_tests.py` and the outline of `main.py` are Udacity's. The network is FCN-8 by Long, Shelhamer and Darrell, 2015, and the images are from the [KITTI road benchmark](https://www.cvlibs.net/datasets/kitti/eval_road.php).

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
