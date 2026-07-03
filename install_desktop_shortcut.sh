#!/bin/bash
# install_desktop_shortcut.sh
# Creates a one-click desktop shortcut to launch the Web UI for YouTube Slide Extractor

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$HOME/Desktop"
DESKTOP_FILE="$DESKTOP_DIR/YouTubeSlideExtractor.desktop"

# Ensure Desktop directory exists
mkdir -p "$DESKTOP_DIR"

# Create the launch script
LAUNCH_SCRIPT="$REPO_DIR/launch_webui.sh"
cat > "$LAUNCH_SCRIPT" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")/webui" || exit
echo "Starting Next.js Server..."
# Launch browser after a slight delay
(sleep 2 && xdg-open http://localhost:3000) &
npm run dev
EOF
chmod +x "$LAUNCH_SCRIPT"

# Create the desktop shortcut
cat > "$DESKTOP_FILE" << EOF
[Desktop Entry]
Version=1.0
Name=Slide Extractor AI
Comment=Launch the YouTube Slide Extractor Web UI
Exec=bash -c "$LAUNCH_SCRIPT"
Terminal=true
Type=Application
Icon=utilities-terminal
Categories=Utility;
EOF

chmod +x "$DESKTOP_FILE"
echo "✅ Desktop shortcut successfully created!"
echo "You can now double-click 'Slide Extractor AI' on your Desktop to launch the Web UI."
