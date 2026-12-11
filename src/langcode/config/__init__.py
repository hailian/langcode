"""分层配置：内置默认 < 用户配置 < 项目配置 < 环境变量。"""

from langcode.config.loader import default_config_path, load_config, project_config_path

__all__ = ["default_config_path", "load_config", "project_config_path"]
