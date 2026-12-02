document.addEventListener('DOMContentLoaded', () => {
  const dialog = document.getElementById('about-dialog');
  if (!dialog) return;

  const body = dialog.querySelector('.about-dialog-body');

  const openAbout = (section) => {
    if (typeof dialog.showModal === 'function' && !dialog.open) {
      dialog.showModal();
    }
    const target = section ? dialog.querySelector(`#about-${section}`) : null;
    if (target) {
      target.scrollIntoView({ block: 'start' });
    } else if (body) {
      body.scrollTop = 0;
    }
  };

  document.querySelectorAll('[data-about-open]').forEach((element) => {
    element.addEventListener('click', (event) => {
      event.preventDefault();
      openAbout(element.getAttribute('data-about-open') || '');
    });
  });

  dialog.querySelector('[data-about-close]')?.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) dialog.close();
  });
});
