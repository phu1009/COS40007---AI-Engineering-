# Logo slot

The page shows `logo.svg` (or `logo.png`) from this folder at the top left, if the file exists.
Nothing is shown without it.

The Swinburne logo is a registered trademark: use only the official master file (for example the one in
your unit's report template) and only where your unit allows it. `logo.*` is git-ignored because the
repository is public; copy the file to the Pi only, then restart the app:

    scp logo.png phu1009@asl-pi.local:/tmp/logo.png
    # then on the Pi
    cp /tmp/logo.png ~/asl/"Group Project"/src/edge/web/static/brand/logo.png
