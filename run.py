#!/usr/bin/env python3
"""
深圳大学Python项目5 - 简化运行脚本
运行: python run.py
"""

import sys
import os

# 确保当前目录在路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def main():
    """主函数"""
    print("=" * 60)
    print("深圳大学Python程序设计 - 项目5")
    print("基于DINOv2的图像检索系统")
    print("=" * 60)

    print("\n请选择运行模式:")
    print("1. 快速演示模式 (自动生成图片并演示)")
    print("2. 交互式模式 (手动操作)")
    print("3. 组件测试模式 (测试各组件)")
    print("4. 构建数据库模式")
    print("5. 执行检索模式")
    print("6. 退出")

    while True:
        choice = input("\n请输入选择 (1-6): ").strip()

        if choice == "1":
            from dinov2_project import main_demo
            main_demo()
            break
        elif choice == "2":
            from dinov2_project import interactive_mode
            interactive_mode()
            break
        elif choice == "3":
            from dinov2_project import test_components
            test_components()
            break
        elif choice == "4":
            image_dir = input("请输入图像目录路径: ").strip()
            if os.path.isdir(image_dir):
                from dinov2_project import create_mock_weights, DINOv2Model, ImageRetrievalSystem
                weights = create_mock_weights(num_layers=4)
                model = DINOv2Model(weights, num_layers=4)
                retrieval_system = ImageRetrievalSystem(model)
                retrieval_system.build_database(image_dir, "my_database")
            else:
                print(f"目录不存在: {image_dir}")
            break
        elif choice == "5":
            query_image = input("请输入查询图像路径: ").strip()
            database_path = input(
                "请输入数据库文件路径 (默认: features/database.pkl): ").strip() or "features/database.pkl"

            if os.path.exists(query_image) and os.path.exists(database_path):
                from dinov2_project import create_mock_weights, DINOv2Model, ImageRetrievalSystem
                weights = create_mock_weights(num_layers=4)
                model = DINOv2Model(weights, num_layers=4)
                retrieval_system = ImageRetrievalSystem(model)
                retrieval_system.load_database(database_path)

                top_k = input("请输入返回结果数量 (默认: 5): ").strip()
                top_k = int(top_k) if top_k else 5

                results = retrieval_system.search(query_image, top_k=top_k)
                retrieval_system.print_results(results)

                visualize = input("是否可视化结果? (y/n): ").strip().lower()
                if visualize == 'y':
                    retrieval_system.visualize_results(query_image, results, "retrieval_results.jpg")
            else:
                if not os.path.exists(query_image):
                    print(f"查询图像不存在: {query_image}")
                if not os.path.exists(database_path):
                    print(f"数据库文件不存在: {database_path}")
            break
        elif choice == "6":
            print("再见!")
            sys.exit(0)
        else:
            print("无效的选择，请重新输入")


if __name__ == "__main__":
    main()