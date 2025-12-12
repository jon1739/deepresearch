# Git 常用命令速查表

## 📍 查看状态和分支

### 查看当前状态
```bash
# 查看当前分支和文件状态（最常用）
git status

# 查看所有分支（* 标记当前分支）
git branch

# 查看所有分支（包括远程分支）
git branch -a

# 查看当前分支名
git rev-parse --abbrev-ref HEAD
```

### 查看提交历史
```bash
# 查看提交历史（简洁版）
git log --oneline

# 查看提交历史（图形化，显示分支关系）
git log --oneline --graph --decorate --all -10

# 查看最近 5 条提交
git log -5
```

### 查看远程仓库
```bash
# 查看远程仓库信息
git remote -v

# 查看远程仓库详细信息
git remote show origin
```

---

## 🌿 分支操作

### 创建和切换分支
```bash
# 创建并切换到新分支
git checkout -b feature/分支名称

# 或者使用新语法（Git 2.23+）
git switch -c feature/分支名称

# 只创建分支（不切换）
git branch feature/分支名称

# 切换到已有分支
git checkout 分支名称
# 或
git switch 分支名称

# 切换到 main 分支
git checkout main
```

### 分支管理
```bash
# 删除本地分支（已合并）
git branch -d 分支名称

# 强制删除本地分支（未合并）
git branch -D 分支名称

# 删除远程分支
git push origin --delete 分支名称
```

---

## 🔄 远程操作

### 拉取和推送
```bash
# 从远程获取最新信息（不合并）
git fetch origin

# 从远程拉取并合并到当前分支
git pull origin main

# 推送当前分支到远程
git push origin 分支名称

# 首次推送新分支并设置跟踪
git push -u origin 分支名称

# 推送所有分支
git push --all origin
```

### 查看本地和远程差异
```bash
# 查看远程有但本地没有的提交
git log HEAD..origin/main --oneline

# 查看本地有但远程没有的提交
git log origin/main..HEAD --oneline

# 查看本地和远程的差异
git diff main origin/main
```

---

## 💾 提交操作

### 基本提交流程
```bash
# 查看修改的文件
git status

# 添加文件到暂存区
git add 文件名
git add .                    # 添加所有修改的文件
git add *.py                 # 添加特定类型的文件

# 提交更改
git commit -m "提交信息"

# 添加并提交（一步完成）
git commit -am "提交信息"
```

### 提交信息规范
```bash
# 功能添加
git commit -m "feat: 添加用户登录功能"

# Bug 修复
git commit -m "fix: 修复登录页面样式问题"

# 代码重构
git commit -m "refactor: 重构用户服务类"

# 文档更新
git commit -m "docs: 更新 README 文档"

# 样式调整
git commit -m "style: 格式化代码"

# 测试相关
git commit -m "test: 添加用户登录单元测试"
```

---

## 🔀 合并操作

### 合并分支
```bash
# 切换到目标分支（通常是 main）
git checkout main

# 拉取最新代码
git pull origin main

# 合并功能分支
git merge feature/分支名称

# 合并后推送到远程
git push origin main
```

### 解决冲突
```bash
# 查看冲突文件
git status

# 手动解决冲突后
git add 冲突文件
git commit -m "解决合并冲突"
```

---

## 🔧 撤销操作

### 撤销工作区修改
```bash
# 撤销单个文件的修改（危险：会丢失修改）
git checkout -- 文件名

# 撤销所有未暂存的修改
git restore .

# 撤销已暂存的文件（取消 add）
git restore --staged 文件名
```

### 撤销提交
```bash
# 撤销最后一次提交（保留修改）
git reset --soft HEAD~1

# 撤销最后一次提交（不保留修改）
git reset --hard HEAD~1

# 修改最后一次提交信息
git commit --amend -m "新的提交信息"
```

---

## 🏷️ 标签操作

```bash
# 创建标签
git tag v1.0.0

# 创建带注释的标签
git tag -a v1.0.0 -m "版本 1.0.0"

# 查看所有标签
git tag

# 推送标签到远程
git push origin v1.0.0

# 推送所有标签
git push origin --tags
```

---

## 🔍 查找和比较

```bash
# 查找包含关键字的提交
git log --grep="关键字"

# 查找修改了某个文件的提交
git log -- 文件名

# 查看文件的修改历史
git log -p 文件名

# 比较两个分支
git diff 分支1 分支2

# 比较工作区和暂存区
git diff

# 比较暂存区和最新提交
git diff --staged
```

---

## 📦 暂存操作（Stash）

```bash
# 暂存当前修改
git stash

# 暂存并添加描述
git stash save "描述信息"

# 查看所有暂存
git stash list

# 恢复最近的暂存
git stash pop

# 恢复指定的暂存（不删除）
git stash apply stash@{0}

# 删除暂存
git stash drop stash@{0}

# 清空所有暂存
git stash clear
```

---

## 🚀 常用工作流程

### 标准开发流程
```bash
# 1. 确保 main 分支是最新的
git checkout main
git pull origin main

# 2. 创建功能分支
git checkout -b feature/新功能

# 3. 开发、修改文件
# ... 编写代码 ...

# 4. 提交更改
git add .
git commit -m "feat: 添加新功能"

# 5. 推送分支到远程
git push -u origin feature/新功能

# 6. 在 GitHub 创建 Pull Request 或本地合并
git checkout main
git merge feature/新功能
git push origin main
```

### 快速检查命令组合
```bash
# 一键查看状态
git status && git branch && git log --oneline -3

# 查看本地和远程同步情况
git fetch origin && git log HEAD..origin/main --oneline
```

---

## ⚙️ 配置相关

```bash
# 查看配置
git config --list

# 设置用户名
git config --global user.name "你的名字"

# 设置邮箱
git config --global user.email "your.email@example.com"

# 设置默认编辑器
git config --global core.editor "vim"

# 设置代理（如果需要）
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890

# 取消代理
git config --global --unset http.proxy
git config --global --unset https.proxy
```

---

## 📝 提交信息规范（Conventional Commits）

- `feat`: 新功能
- `fix`: Bug 修复
- `docs`: 文档更新
- `style`: 代码格式调整（不影响功能）
- `refactor`: 代码重构
- `perf`: 性能优化
- `test`: 测试相关
- `chore`: 构建/工具/依赖相关
- `ci`: CI/CD 相关

---

## 💡 实用技巧

### 查看文件变更
```bash
# 查看某个文件的所有变更
git log -p 文件名

# 查看某个文件在特定提交中的内容
git show 提交ID:文件名
```

### 清理操作
```bash
# 清理未跟踪的文件和目录
git clean -fd

# 预览将要清理的文件（不实际删除）
git clean -n
```

### 别名设置（可选）
```bash
# 设置常用命令的别名
git config --global alias.st status
git config --global alias.co checkout
git config --global alias.br branch
git config --global alias.ci commit

# 使用别名
git st    # 等同于 git status
git co main  # 等同于 git checkout main
```

---

**提示**：建议将常用命令添加到你的 shell 配置文件中，或使用 Git 别名来简化操作。

