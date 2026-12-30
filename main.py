"""Entrypoint for offline analysis or a new inference run."""
import argparse
from pathlib import Path
from corpus import ROOT, reconstruct, index_table
from encode import generate
from evaluate import table, evaluate, save_results

def main():
    parser=argparse.ArgumentParser(description="Сравнение моделей поиска перевода")
    parser.add_argument("--out",type=Path,default=ROOT/"run_local")
    parser.add_argument("--raw",type=Path,help="Каталог с тремя исходными TXT")
    parser.add_argument("--tt-dir",type=Path,help="Локальные файлы Tatoeba v1")
    parser.add_argument("--batch-size",type=int,default=48)
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument("--full",action="store_true",help="Заново вычислить векторы для обоих корпусов")
    opts.add_argument("--prepare",action="store_true",help="Выгрузить локальную таблицу фрагментов без моделей")
    args=parser.parse_args()
    if args.batch_size<=0:parser.error("--batch-size должен быть больше нуля")
    if (args.full or args.prepare) and not args.raw:
        parser.error("Нужен путь --raw к исходным TXT")
    if args.out.resolve() in [(ROOT/k).resolve() for k in ["results","data","scores"]]:
        parser.error("Укажите другой каталог для нового расчёта")
    args.out.mkdir(exist_ok=True,parents=True)
    if args.prepare:
        d=reconstruct(args.raw)
        d[["id","part","ko","en","ru","ko_n","en_n","ru_n","review","ko_line","en_line","ru_line"]].to_csv(
            args.out/"parallel_300.csv",index=False,encoding="utf-8-sig")
        print("Подготовлено 300 троек для локального анализа.")
        return
    folder=ROOT/"scores"
    if args.full:
        folder=args.out/"scores"
        if (folder/"checksums.json").exists():
            parser.error("Для нового эксперимента выберите пустой каталог")
        generate(folder,args.raw,args.tt_dir,batch_size=args.batch_size)
    out=evaluate(folder)
    save_results(out,args.out)
    print("Роман, P@1 в процентах")
    print(table(out["metrics"]).to_string())
    print("Результаты сохранены в",args.out)

if __name__=="__main__":
    main()
