fn main() {
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        if std::path::Path::new("icon/Main.png").exists() {
            res.set_icon("icon/Main.png");
        }
        let _ = res.compile();
    }
}