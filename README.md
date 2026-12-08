# ascii_verse_code

Code behind the [@ascii.verse](https://www.instagram.com/ascii.verse/) letter-art videos. Each script draws its animation live in your terminal, in colour letters.

## tv_girl.py

Two people hold each other in the dark, one lit pink and one lit blue. They breathe together, her head tips back a little with each breath, the pink and blue light swell and fade in turn, and the film grain shimmers. It loops every 20 seconds.

## How to run

You need Python 3.9 or newer.

```bash
git clone git@github.com:thapasamir/ascii_verse_code.git
cd ascii_verse_code
pip install numpy pillow
python tv_girl.py
```

Press **Ctrl+C** to stop.

To animate your own picture instead:

```bash
python tv_girl.py path/to/picture.png
```

## Tips

- Use a terminal with true colour: VS Code, iTerm2, kitty, WezTerm or Windows Terminal. The built-in macOS Terminal may show the colours wrong.
- The art fits itself to the window. Make the window bigger or the font smaller for more detail. It redraws when you resize.
- If it looks squashed or stretched, change `CHAR_ASPECT` near the top of the script (try 1.8 to 2.2).
