const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const url=process.env.ECELL_WEB_URL || 'https://lsymserver.uv.es/lsym/ecell/';
const reportDir=process.env.ECELL_REPORT_DIR || __dirname;
const engine=process.env.ECELL_ENGINE_URL;
assert.ok(engine, 'Set ECELL_ENGINE_URL to the running test engine');
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
 const cdp=await browser.newBrowserCDPSession();
 const report={browser:browser.version(),hostOS:process.platform,architecture:process.arch,url,engine,cases:[],errors:[]};
 async function contextWithPermission(setting) {
  const context=await browser.newContext({locale:'en-US',viewport:{width:1440,height:1000}});
  const {browserContextIds}=await cdp.send('Target.getBrowserContexts');
  const id=browserContextIds[0];
  const permission=setting=>cdp.send('Browser.setPermission',{permission:{name:'loopback-network'},origin:new URL(url).origin,setting,browserContextId:id});
  await permission(setting);
  const page=await context.newPage();
  page.on('pageerror',e=>report.errors.push(e.message));
  await page.goto(url,{waitUntil:'domcontentloaded'});
  await page.getByRole('button',{name:'SIMULATION',exact:true}).click();
  await page.locator('#engine-server-url').fill(engine);
  return {context,page,permission};
 }
 async function check(page) {
  await page.getByRole('button',{name:'Check connection',exact:true}).click();
  await page.waitForFunction(()=>{
   const status=document.querySelector('.engine-connection-check [role=status]');
   return status && !status.textContent.includes('Checking');
  },null,{timeout:65000});
  return page.locator('.engine-connection-check [role=status]').innerText();
 }
 try {
  if(process.env.ECELL_EXPECTED_CHROME_MAJOR) assert.equal(report.browser.split('.')[0],process.env.ECELL_EXPECTED_CHROME_MAJOR);
  {
   const {context,page,permission}=await contextWithPermission('denied');
   let requests=0;page.on('request',r=>{if(/https?:\/\/(localhost|127\.|\[::1\])/.test(r.url()))requests++;});
   await delay(5500);
   assert.equal(requests,0,'Blocked permission must not generate background requests');
   const blocked=await check(page);assert.match(blocked,/browser has blocked/i);assert.equal(requests,0);
   const help=await page.locator('.engine-connection-help').innerText();assert.match(help,/Site settings/);
   await permission('granted');
   const recovered=await check(page);assert.match(recovered,/Connected to E-Cell4/);
   await page.locator('#engine-server-url').fill(engine.replace('127.0.0.1','[::1]'));
   const alias=await check(page);assert.match(alias,/Connected to E-Cell4/);
   assert.equal(await page.locator('#engine-server-url').inputValue(),engine);
   report.cases.push({name:'denied, reallowed, IPv6 to IPv4 custom port',blocked,recovered,alias});
   await page.getByRole('combobox',{name:'Language',exact:true}).selectOption('es');
   assert.equal(await page.locator('html').getAttribute('lang'),'es');
   assert.match(await page.getByRole('link',{name:'MANUAL',exact:true}).getAttribute('href'),/manual-es.html$/);
   await page.reload({waitUntil:'domcontentloaded'});
   assert.equal(await page.getByRole('combobox',{name:'Idioma',exact:true}).inputValue(),'es');
   await page.getByRole('button',{name:'SIMULACIÓN',exact:true}).click();
   await page.locator('#engine-server-url').fill(engine);
   await permission('denied');
   await page.getByRole('button',{name:'Comprobar conexión',exact:true}).click();
   await page.waitForFunction(()=>document.querySelector('.engine-connection-check [role=status]')?.textContent.includes('ha bloqueado'));
   report.cases.push({name:'Spanish permission instructions and language persistence',text:await page.locator('.engine-connection-check [role=status]').innerText()});
   await page.getByRole('combobox',{name:'Idioma',exact:true}).selectOption('en');
   assert.match(await page.getByRole('link',{name:'MANUAL',exact:true}).getAttribute('href'),/manual-en.html$/);
   await context.close();
  }
  {
   const {context,page,permission}=await contextWithPermission('prompt');
   let requests=0;page.on('request',r=>{if(/https?:\/\/(localhost|127\.|\[::1\])/.test(r.url()))requests++;});
   await delay(5500);assert.equal(requests,0,'Opening the editor must not request local permission automatically');
   await permission('granted');
   assert.match(await check(page),/Connected to E-Cell4/);
   await page.getByRole('button',{name:'LOAD',exact:true}).click();
   await page.getByRole('heading',{name:'Server examples',exact:true}).waitFor();
   await page.getByRole('button',{name:'dos_bastones_cruzados.ec4',exact:true}).click();
   await page.getByRole('dialog').waitFor({state:'hidden'});
   const simulation=page.waitForResponse(r=>r.url().startsWith(engine+'/simulate_stream')&&r.request().method()==='POST',{timeout:120000});
   simulation.catch(()=>{});
   await page.getByRole('button',{name:'▶ RUN',exact:true}).click();
   await page.getByRole('button',{name:'Start simulation',exact:true}).click();
   const response=await simulation;assert.equal(response.status(),200);
   const events=(await response.text()).trim().split('\n').map(line=>JSON.parse(line));
   const result=events.find(event=>event.type==='result');assert.ok(result,'Real engine must return completed results');
   const errors=events.filter(event=>event.type==='error');assert.equal(errors.length,0);
   await page.getByRole('heading',{name:'Simulation complete',exact:true}).waitFor({timeout:120000});
   const complete=await page.getByRole('dialog').innerText();
   assert.doesNotMatch(complete,/does not support saved-result|could not save/i);
   report.cases.push({name:'LOAD server example, RUN, real result and saved files',model:'dos_bastones_cruzados.ec4',http:response.status(),eventCount:events.length,resultKeys:Object.keys(result.result),savedDataKeys:Object.keys(result.result.saved_data||{}),dialog:complete});
   assert.ok(result.result.saved_data,'Engine must save this real test run');
   report.editorVersion=await page.locator('.nav-editor-version').innerText();
   if(process.env.ECELL_EXPECTED_EDITOR_VERSION) assert.equal(report.editorVersion, 'Editor v'+process.env.ECELL_EXPECTED_EDITOR_VERSION);
   report.cases.push({name:'prompt state has no automatic local requests',passed:true});
   await context.close();
  }
  assert.deepEqual(report.errors,[]);
  report.passed=true;
 } catch(error) {
  report.failure=error.message;
  throw error;
 } finally {
  fs.writeFileSync(path.join(reportDir,'verification-public.json'),JSON.stringify(report,null,2));
  console.log(JSON.stringify(report,null,2));await browser.close();
 }
})().catch(error=>{console.error(error);process.exitCode=1;});
