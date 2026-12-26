// Sets light or dark mode before anything is drawn. The app itself continues in src/lib/theme.ts.
(function(){var t='dark';try{t=localStorage.getItem('quickfitr-theme')||'dark'}catch(e){}
if(t==='system')t=matchMedia('(prefers-color-scheme: light)').matches?'light':'dark'
if(t!=='light')t='dark'
document.documentElement.dataset.theme=t
if(t==='light')document.querySelector('meta[name=theme-color]').setAttribute('content','#f5f6f8'),document.querySelector('meta[name=apple-mobile-web-app-status-bar-style]').setAttribute('content','default')})()
