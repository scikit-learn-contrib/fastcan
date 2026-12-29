FROM mcr.microsoft.com/devcontainers/base:jammy

RUN curl -fsSL https://pixi.sh/install.sh | PIXI_HOME=/usr/local bash \
    && pixi info

# set some user and workdir settings to work nicely with vscode
USER vscode
WORKDIR /home/vscode

RUN echo 'eval "$(pixi completion -s bash)"' >> /home/vscode/.bashrc
