# Deep AVSR Metamers

**What does a speech-recognition AI actually "hear"?** This project answers that by generating *metamers*: synthetic sounds that a neural network treats as identical to a real recording, even though they may sound very different to a person. If a metamer still sounds like the original to human listeners, the model is capturing something people also rely on. If it sounds like noise, the model is ignoring information that humans use.

The model studied here is **AVSR** (audio-visual speech recognition, from the [deep_avsr](https://github.com/lordmartian/deep_avsr) project). It transcribes speech by both listening to the audio and watching the speaker's lips. The method follows [Feather et al. 2023, *Model metamers reveal divergent invariances between biological and artificial neural networks*](https://github.com/jenellefeather/model_metamers_pytorch).

## How it works

```mermaid
flowchart LR
    A["Real recording<br/>(sound + lip video)"] --> M["Speech model<br/>(AVSR, frozen)"]
    M --> T["Internal response<br/>to the real sound"]

    N["Random noise"] --> L{{"Adjust the sound until<br/>the model's internal response<br/>matches the target"}}
    T --> L
    L --> X["Metamer<br/>(new sound file)"]
    X --> C["Compare: does the model,<br/>and do people, still hear<br/>the same words?"]
```

1. Play a real recording through the model and record its internal response at a chosen layer.
2. Start from random noise and repeatedly nudge it, by gradient descent, until the model's response to it matches that target.
3. Convert the result back into audio and test whether the model, and human listeners, still recognize it.

Inside the model, audio and video are processed separately and then combined:

```mermaid
flowchart LR
    S["Sound<br/>(spectrogram)"] --> AE["Audio encoder"]
    V["Lip video"] --> VE["Video encoder"]
    AE --> F["Fusion<br/>(combine audio + video)"]
    VE --> F
    F --> D["Joint decoder"]
    D --> O["Predicted text"]
```

Metamers can be matched at any of these stages. Earlier stages capture low-level sound features. Later stages capture what the model "thinks" is being said.

## Running it

| Script | What it does |
|---|---|
| [`scripts/run_audio_visual_42_metamers.py`](scripts/run_audio_visual_42_metamers.py) | **Main script.** Makes metamers for 42 natural sounds (speech, music, environmental). |
| [`scripts/run_av_eval_metamers.py`](scripts/run_av_eval_metamers.py) | Makes metamers for lip-reading video clips (LRW and LRS2 datasets), with and without the video. |
| [`scripts/run_av_metamer_grid.py`](scripts/run_av_metamer_grid.py) | Sweeps settings (layer, number of steps, and so on) and summarizes the results. |

```bash
python scripts/run_audio_visual_42_metamers.py --target-layer audioEncoder --n-iters 500
```

You will need the pretrained AVSR weights (`audio-visual.pt`) from the deep_avsr project. Set their location with `--weights`.

`website/` contains an interactive browser for listening to the metamers and comparing them layer by layer.
