# Deep AVSR Metamer

Generates model metamers for the trained audio-visual speech recognition network AVNet (deep_avsr): inputs optimized to match the network's internal activations for natural sounds and LRW/LRS2 clips, then scored with AVNet's own decoder. Built on the [Feather et al. 2023](https://github.com/jenellefeather/model_metamers_pytorch) metamer framework.

Main script: [`scripts/run_audio_visual_42_metamers.py`](scripts/run_audio_visual_42_metamers.py) (metamers for the 42 MUSHRA natural sounds). Use [`scripts/run_av_metamer_grid.py`](scripts/run_av_metamer_grid.py) for parameter sweeps.

![AVNet architecture](avnet_architecture.png)
