// Filter before Streamlit validates each file. Keep the widget's server-side allowlist.
(() => {
  if (window.vantageFolderFilter) return;
  window.vantageFolderFilter = true;
  const selector = '.st-key-library input[type=file][webkitdirectory]';
  const types = new Set(PHOTO_EXTENSIONS);
  const supported = name => types.has(name.slice(name.lastIndexOf('.')).toLowerCase());

  document.addEventListener('change', event => {
    const input = event.target;
    if (!input.matches(selector)) return;
    const photos = new DataTransfer();
    for (const file of input.files) {
      if (supported(file.name)) photos.items.add(file);
    }
    if (photos.files.length !== input.files.length) input.files = photos.files;
  }, true);

  // A dropped directory must be enumerated before its children can be filtered.
  async function collect(entry, photos) {
    if (entry.isFile) {
      if (supported(entry.name)) {
        photos.items.add(await new Promise((ok, fail) => entry.file(ok, fail)));
      }
      return;
    }
    const reader = entry.createReader();
    while (true) {
      const batch = await new Promise((ok, fail) => reader.readEntries(ok, fail));
      if (!batch.length) break;
      for (const child of batch) await collect(child, photos);
    }
  }

  document.addEventListener('drop', async event => {
    const zone = event.target.closest('[data-testid="stFileUploaderDropzone"]');
    const input = zone?.querySelector(selector);
    if (!input || input.disabled) return;
    const entries = Array.from(event.dataTransfer.items, item => item.webkitGetAsEntry?.());
    if (!entries.length || entries.some(entry => !entry)) return;
    event.preventDefault();
    event.stopPropagation();
    event.target.dispatchEvent(new DragEvent('dragleave', {
      bubbles: true, dataTransfer: event.dataTransfer
    }));
    try {
      const photos = new DataTransfer();
      for (const entry of entries) await collect(entry, photos);
      if (!input.isConnected || !input.matches(selector)) return;
      input.files = photos.files;
      input.dispatchEvent(new Event('change', {bubbles: true}));
    } catch {
      window.alert('Could not read the dropped folder. Try the Upload directories button.');
    }
  }, true);
})();
