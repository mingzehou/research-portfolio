import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './tests', testMatch: '**/*.spec.ts', timeout: 45000, workers: 1,
  use: { baseURL: 'http://127.0.0.1:8766', viewport: { width: 1440, height: 1000 }, colorScheme: 'light', trace: 'retain-on-failure' },
  webServer: { command: 'python -m services.api.server', url: 'http://127.0.0.1:8766/api/health', reuseExistingServer: false,
    env: { BIOCLAW_PORT: '8766', BIOCLAW_DATA_DIR: '.local/e2e-'+Date.now(), BIOCLAW_API_KEY: '', BIOCLAW_MODEL: '', BIOCLAW_EMBEDDING_MODEL: '' } },
  reporter: [['list'], ['json', { outputFile: 'test-results/browser-results.json' }]],
});
