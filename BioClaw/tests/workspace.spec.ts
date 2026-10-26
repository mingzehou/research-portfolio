import { test, expect, type Page } from '@playwright/test';
import { mkdir } from 'node:fs/promises';

test.beforeAll(async()=>{ await mkdir('docs/screenshots', { recursive: true }); });
async function capture(page:Page, name:string, fullPage=true){
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.evaluate(async()=>{
    (document.activeElement as HTMLElement)?.blur?.();
    window.scrollTo(0,0);
    for(const image of document.images) image.loading='eager';
    await Promise.all(Array.from(document.images).map(image=>image.decode().catch(()=>{})));
    await document.fonts.ready;
    await new Promise<void>(resolve=>requestAnimationFrame(()=>resolve()));
  });
  expect(await page.evaluate(()=>Array.from(document.images).filter(image=>!image.complete||image.naturalWidth===0).map(image=>image.src))).toEqual([]);
  await page.screenshot({path:'docs/screenshots/'+name,fullPage,animations:'disabled'});
}
test('project overview, responsive layouts and light/dark themes', async({page})=>{
  const errors:string[]=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto('/');
  await expect(page.getByRole('heading',{name:'从研究目标， 到可复现的结果。'})).toBeVisible();
  await capture(page,'overview-desktop.png');
  await page.setViewportSize({width:390,height:844});
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await capture(page,'overview-mobile.png');
  await page.emulateMedia({colorScheme:'dark',reducedMotion:'reduce'});
  await page.setViewportSize({width:1440,height:1000});
  await capture(page,'overview-dark.png');
  expect(errors).toEqual([]);
});

test('skill search, categories, details, permissions and installation controls',async({page})=>{
  await page.goto('/#skills');
  await expect(page.getByRole('heading',{name:'为研究，找到合适的工具。'})).toBeVisible();
  await capture(page,'skills-desktop.png',false);
  expect(await page.locator('.skill-preview img').evaluateAll(images=>images.every(image=>image.getBoundingClientRect().bottom<=image.parentElement!.getBoundingClientRect().bottom))).toBe(true);
  await page.getByRole('textbox',{name:'搜索技能'}).fill('heatmap');
  await expect(page.locator('.skill-card')).toHaveCount(1);
  await page.locator('.skill-card').click();
  const dialog=page.getByRole('dialog');
  await expect(dialog.getByRole('heading',{name:'表达矩阵热图'})).toBeVisible();
  await expect(dialog.getByText('本地适配器可用',{exact:false})).toBeVisible();
  await dialog.getByText('运行依赖',{exact:true}).click();
  await expect(dialog.getByText('numpy >=1.20')).toBeVisible();
  await dialog.getByRole('button',{name:'停用',exact:true}).click();
  await expect(dialog.getByRole('button',{name:'启用',exact:true})).toBeVisible();
  await dialog.getByRole('button',{name:'启用',exact:true}).click();
  await expect(dialog.getByRole('button',{name:'停用',exact:true})).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).not.toBeVisible();
  await page.getByRole('textbox',{name:'搜索技能'}).fill('nothing-xyz');
  await expect(page.getByRole('heading',{name:'没有匹配的 Skill'})).toBeVisible();
  await page.getByRole('button',{name:'重置筛选'}).click();
  await page.setViewportSize({width:390,height:844});
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await capture(page,'skills-mobile.png',false);
});

test('real heatmap workflow, explicit permissions, result download and rerun',async({page})=>{
  const errors:string[]=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto('/#workbench');
  await page.getByRole('button',{name:'新建研究任务'}).click();
  await expect(page.getByRole('heading',{name:'从一个示例开始'})).toBeVisible();
  await capture(page,'workbench-desktop.png');
  await page.getByRole('button',{name:'绘制表达热图 样本与基因表达模式'}).click();
  await expect(page.getByLabel('研究目标')).toHaveValue('对表达矩阵逐行标准化并绘制热图');
  await page.getByRole('button',{name:'生成计划',exact:true}).click();
  await expect(page.getByRole('heading',{name:'运行计划'})).toBeVisible();
  await expect(page.getByRole('button',{name:'确认并执行'})).toBeDisabled();
  await capture(page,'plan-desktop.png');
  await page.getByRole('checkbox',{name:'我已检查文件、参数与权限，同意执行此计划'}).check();
  await page.getByRole('button',{name:'确认并执行'}).click();
  await expect(page.getByText('分析完成',{exact:true})).toBeVisible();
  await expect(page.locator('.result-chart')).toBeVisible();
  const downloadEvent=page.waitForEvent('download');
  await page.getByRole('button',{name:'heatmap-matrix.csv'}).click();
  expect((await downloadEvent).suggestedFilename()).toBe('heatmap-matrix.csv');
  await capture(page,'result-desktop.png');
  await page.reload();
  await expect(page.getByText('分析完成',{exact:true})).toBeVisible();
  await page.getByRole('button',{name:'重跑计划'}).click();
  await expect(page.getByRole('heading',{name:'运行计划'})).toBeVisible();
  await expect(page.getByRole('button',{name:'确认并执行'})).toBeDisabled();
  await page.setViewportSize({width:390,height:844});
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await capture(page,'workbench-mobile.png');
  expect(errors).toEqual([]);
});

test('knowledge indexing, retrieval, selected-context chat and session isolation',async({page})=>{
  await page.goto('/#knowledge');
  await page.getByRole('button',{name:'新建研究任务'}).click();
  await page.getByRole('link',{name:'知识库',exact:true}).click();
  await page.getByRole('button',{name:'填入示例笔记'}).click();
  await page.getByRole('button',{name:'保存并建立索引'}).click();
  await expect(page.locator('.document-list').getByText('表达矩阵分析说明',{exact:true})).toBeVisible();
  await page.getByLabel('检索问题').fill('热图标准化');
  await page.getByRole('button',{name:'检索',exact:true}).click();
  await expect(page.locator('.retrieval-hit').first()).toBeVisible();
  await capture(page,'knowledge-desktop.png');
  await page.getByRole('link',{name:'工作台',exact:true}).last().click();
  await page.getByRole('button',{name:'智能对话'}).click();
  await page.getByRole('checkbox',{name:'表达矩阵分析说明'}).check();
  await page.getByLabel('研究目标').fill('热图如何标准化？');
  await page.getByRole('button',{name:'发送',exact:true}).click();
  await expect(page.locator('.message.assistant')).toContainText('[表达矩阵分析说明]');
  await page.getByRole('button',{name:'新建研究任务'}).click();
  await page.getByRole('link',{name:'知识库',exact:true}).click();
  await expect(page.getByText('还没有知识文档',{exact:true})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
});
