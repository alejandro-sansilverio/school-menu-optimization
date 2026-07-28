# Executa a calibração irace do NSGA-II no nível SEMANAL.
#   Rscript run_semana.R
# Cada execução do alvo roda o GA no orçamento de produção (900k avaliações),
# então a corrida é longa (~horas). No Windows o alvo é o .bat.
library(irace)
s <- readScenario("scenario-semana.txt")
s$targetRunner <- if (.Platform$OS.type == "windows") "./target-runner.bat" else "./target-runner"
conf <- irace(scenario = s)
cat("\n=== MELHOR(ES) CONFIG(S) — SEMANA ===\n")
print(removeConfigurationsMetaData(conf))
saveRDS(conf, "./execucao/semana/melhores.rds")
write.csv(removeConfigurationsMetaData(conf), "./execucao/semana/melhores.csv", row.names = FALSE)
