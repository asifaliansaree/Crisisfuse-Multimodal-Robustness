# Demo script (about 90 seconds)

**Before the viva:** plug in the laptop, open a terminal in the project folder and run the first command once. The models are cached, so the demo itself does not need the internet. If it tries to go online, run `export HF_HUB_OFFLINE=1` first.

**1. The image rescues the text.** The picture is an aerial view of storm debris.

```bash
.venv/bin/python scripts/demo.py --image-id 909437299640778752_0
```

Say: "The text is *Nation's littlest post office beats Irma*. It sounds like a light story, so the text model says not informative. The image model sees destroyed buildings and is almost certain. Fusion gets it right. Now look at the lower lines: when we hide the image, the system goes back to what the text alone suggests. The cascade was unsure about the text, so it called the image model."

**2. The text rescues the image.** The picture is a flooded church.

```bash
.venv/bin/python scripts/demo.py --image-id 909700593093976064_0
```

Say: "Here the text states the damage clearly, but the image model is unsure. Fusion is right again, and the cascade never needed the image model. That is how it saves time."

**3. Optional: your own sentence, with no image.**

```bash
.venv/bin/python scripts/demo.py --text "Bridge collapsed near the river, families need boats and clean water"
```

Say: "There is no image, so the system falls back to the text model."

These two posts were chosen because they show fusion working. Say so if asked. Fusion also fails: for 57 test posts both single models were wrong.

**If the demo breaks:** open `notebooks/02_baselines_and_fusion.ipynb`. It is already executed.
