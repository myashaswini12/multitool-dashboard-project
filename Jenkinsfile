
pipeline {
    agent any

    stages {
        stage('Checkout') {
            steps {
                git branch: 'main',
                    url: 'https://github.com/myashaswini12/multitool-dashboard-project.git'
            }
        }

        stage('Verify Project') {
            steps {
                dir('proj9') {
                    bat 'if not exist Dockerfile exit /b 1'
                    bat 'if not exist outputs\\dashboard.html exit /b 1'
                }
            }
        }

        stage('Build Docker Image') {
            steps {
                dir('proj9') {
                    bat '"C:/Users/M Yashaswini/AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe" build -t multitool-dashboard .'
                }
            }
        }

        stage('Deploy Container') {
            steps {
                bat '"C:/Users/M Yashaswini/AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe" rm -f multitool-dashboard-container || exit /b 0'

                bat '"C:/Users/M Yashaswini/AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe" run -d -p 8083:80 --name multitool-dashboard-container multitool-dashboard'
            }
        }
    }

    post {
        success {
            echo 'Dashboard deployed successfully!'
        }
        failure {
            echo 'Dashboard deployment failed!'
        }
    }
}
