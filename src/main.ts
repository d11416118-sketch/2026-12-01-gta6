import { GameWorld } from './core/GameWorld';

async function bootstrap(): Promise<void> {
  let app = document.getElementById('app');
  if (!app) {
    app = document.createElement('div');
    app.id = 'app';
    document.body.appendChild(app);
  }

  try {
    const world = await GameWorld.create(app);
    world.start();

    if (import.meta.hot) {
      import.meta.hot.dispose(() => {
        world.dispose();
      });
    }
  } catch (err) {
    console.error('Failed to initialize 箱庭世界:', err);
    const errorBox = document.createElement('div');
    errorBox.style.cssText =
      'position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:#0d1321;color:#f8fafc;padding:24px;text-align:center;';
    const message = err instanceof Error ? err.message : String(err);
    errorBox.innerHTML = `<div><h2 style="margin:0 0 8px;color:#f87171;">無法啟動箱庭世界</h2><p style="margin:0;opacity:0.8;">${message}</p></div>`;
    app.appendChild(errorBox);
  }
}

void bootstrap();
