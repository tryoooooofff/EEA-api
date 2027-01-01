# v28 资源/保存预检

起始当前分支 `arena/eb2fd297-eea`、HEAD `9409e39b435439ba240581a7f08c44ca63b2a39b`；用户原有应用代码修改与未跟踪目录均保留不动。原磁盘根可用约 8 MiB，/run 57 MiB，/dev/shm 9 MiB，空间不足以保留完整新 optimizer。

已先比较 v27 原始 F8870 模型与 optimizer 和同机清洁远端恢复副本逐字节相同、校验 F1013 模型 SHA 和完整重组 optimizer SHA、确认 v27/v18 远端保存提交均为当前远端分支祖先。清理了 F8870 的冗余 clean 恢复副本（保留训练原件与远端），以及 **临时 F1013 clean recovery checkout 的 Git 元数据**（保留其工作树模型文件和远端）；再逐字节验证 F1013 四个 optimizer 冗余分块合起来等于仍保留的完整 `/dev/shm/eea_v18_remote_reassembled.pt` 后删除这些分块。没有改写或删除原仓库 `.git`、任何历史唯一模型/完整 optimizer、数据、用户修改或 sealed。释放后 `/dev/shm` 约 612 MiB，可容纳一组新 checkpoint、打包和干净下载，归档后仍须重新检查。该清理不应解读成异机备份，F1013 和 F8870 原远端均保留。
2026-12-14 23:xx UTC: prior to retaining best-so-far checkpoints, byte-compared F1013 original optimizer, local reconstruction, remote reconstruction, and concatenated four old chunks. Removed only the redundant local reconstruction and old chunks, preserving original and remote reconstruction, model and remote ancestor e2036b4. Created hardlinks to F20870 model and optimizer; F14870 had already been deleted by the original rotating-checkpoint policy, so it cannot be selected despite its higher dev result. Future best tracking retains newer dev-best checkpoints locally; hardlinks remain temporary until independently archived.

2026-12-15 01:17 UTC: root free space below 1 MiB; removed a 2,530,448-byte pip HTTP cache entry under ~/.cache/pip (regenerable cache, not a model, source, user workspace or sealed data). Training continued.

03:01 UTC 归档第一次失败：无检出 partial clone 的普通 `git commit` 为检查 index 触发懒加载历史大 blob，将共享内存填满；没有提交或推送。删除本次失败所产生的 240 MiB `tmp_pack`，保留完整模型、optimizer 和已写入暂存仓库的对象。改为 `git write-tree --missing-ok` 加 `git commit-tree`，避免读取旧 blob；结果以实际推送及恢复验证为准。
