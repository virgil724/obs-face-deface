; Traditional Chinese (zh-TW) overrides for the obs-face-deface installer.
; Layered on top of Inno Setup's own ChineseTraditional.isl (or Default.isl on
; compilers that do not ship it): only project-specific strings live here.

[LangOptions]
LanguageName=繁體中文
LanguageID=$0404
LanguageCodePage=950

[Messages]
WelcomeLabel2=本精靈將在您的電腦上安裝 [name/ver]。%n%n建議您在繼續之前先關閉 OBS Studio 及其他正在執行的應用程式。
FinishedLabel=安裝程式已完成在您的電腦上安裝 [name]。現在可以重新開啟 OBS Studio 並套用「人臉遮罩 (MediaPipe)」效果濾鏡。
