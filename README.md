# Notes

Personal research notes and visual write-ups. The site renders Markdown notes through `note.html` and also serves standalone HTML articles from directories with their own `index.html`.

## Pages

- Markdown notes are registered in `notes.json` and stored under `posts/`.
- Visual HTML articles can live at a path such as `gpt-native-image/index.html` and are linked with an `href` entry in `notes.json`.
- The GPT Native Image article is available at `/notes/gpt-native-image/` on the static site and at `gpt-native-image/index.html` in this repository.

## Local preview

```bash
python3 -m http.server 8765
```

Open `http://localhost:8765/` in a browser. Keep relative asset paths inside each article so the same files work from GitHub Pages and from the repository root.
